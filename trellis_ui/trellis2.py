"""
Trellis UI - the networks of TRELLIS.2 in plain PyTorch.

The original code needs several CUDA modules that must be compiled for every system. For a single object they can be
left out: its sparse tensors are then simply a list of voxels (n x 3 positions) and their values (n x channels), and the
only thing that is left to do by hand is to find the neighbours of a voxel. The results are the same.

    PhotoReader     DINOv3, what TRELLIS.2 sees photos with
    Transformer     the three networks that turn noise into the rough shape, the shape and the surface
    Decoder         from a latent to voxels: 16 times finer, 7 values per voxel for the shape or 6 for the surface
    surface()       from the values of the shape decoder to triangles

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later. Rewritten after microsoft/TRELLIS.2 (MIT, see licenses/TRELLIS.2.txt), PhotoReader after the
DINOv3 of Hugging Face transformers (Apache 2.0).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

# The four voxels around an edge of the grid that ends in the far corner of the first one, for an edge along x, y and z
AROUND = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                       [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                       [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], dtype=torch.int32)
ROWS = 200_000                          # voxels that are processed at once where the values of all take much memory


# --------------------------------------------------------------------------- photos


class ReaderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-5), nn.LayerNorm(width, eps=1e-5)
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.qkv, self.attn.proj = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width)
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.gamma_1, self.gamma_2 = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))

    def forward(self, x, turn):
        q, k, v = self.attn.qkv(self.norm1(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        answer = F.scaled_dot_product_attention(turn(q), turn(k), v).transpose(1, 2).flatten(2)
        x = x + self.gamma_1 * self.attn.proj(answer)
        return x + self.gamma_2 * self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class PhotoReader(nn.Module):
    """DINOv3 ViT-L/16. The weights have the names of the timm library."""

    def __init__(self, width=1024, depth=24, heads=16):
        super().__init__()
        self.cls_token, self.reg_token = (nn.Parameter(torch.zeros(1, n, width)) for n in (1, 4))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, width, 16, 16)
        self.blocks = nn.ModuleList(ReaderBlock(width, heads) for _ in range(depth))
        self.quarter = width // heads // 4

    def forward(self, pixels):
        x = self.patch_embed.proj(pixels)
        rows, columns = x.shape[-2:]
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), self.reg_token.expand(len(x), -1, -1),
                       x.flatten(2).transpose(1, 2)], 1)
        # Positions are told by turning pairs of values. Every patch has its angles, the first five tokens have none.
        places = torch.cartesian_prod(*(2 * (torch.arange(n, device=x.device) + 0.5) / n - 1 for n in (rows, columns)))
        speeds = 100 ** -(torch.arange(self.quarter, device=x.device) / self.quarter)
        angles = (2 * math.pi * places[:, :, None] * speeds).flatten(1).repeat(1, 2)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        def turn(q):
            first, q = q[:, :, :5], q[:, :, 5:]
            a, b = q.chunk(2, -1)
            return torch.cat([first, q * cos + torch.cat([-b, a], -1) * sin], 2)

        for block in self.blocks:
            x = block(x, turn)
        return F.layer_norm(x, x.shape[-1:])


# --------------------------------------------------------------------------- from noise to latents


class Scale(nn.Module):
    """Brings the vectors of every attention head to a learned length."""

    def __init__(self, heads, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(heads, width))

    def forward(self, x):
        return (F.normalize(x.float(), dim=-1) * self.gamma * x.shape[-1] ** 0.5).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width, heads, context=0):
        super().__init__()
        self.heads = heads
        if context:
            self.to_q, self.to_kv = nn.Linear(width, width), nn.Linear(context, 2 * width)
        else:
            self.to_qkv = nn.Linear(width, 3 * width)
        self.q_rms_norm, self.k_rms_norm = Scale(heads, width // heads), Scale(heads, width // heads)
        self.to_out = nn.Linear(width, width)

    def forward(self, x, context=None, angles=None):
        """x: n x width. The voxels look at each other (angles tell where they are) or at the photo (context)."""
        if context is None:
            q, k, v = self.to_qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(1)
        else:
            q = self.to_q(x).unflatten(-1, (self.heads, -1))
            k, v = self.to_kv(context).unflatten(-1, (2, self.heads, -1)).unbind(1)
        q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        if angles is not None:
            q, k = (torch.view_as_real(torch.view_as_complex(y.float().unflatten(-1, (-1, 2))) * angles)
                    .flatten(-2).to(y.dtype) for y in (q, k))
        answer = F.scaled_dot_product_attention(*(y.transpose(0, 1)[None] for y in (q, k, v)))
        return self.to_out(answer[0].transpose(0, 1).flatten(1))


class Block(nn.Module):
    def __init__(self, width, context, heads, inner):
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(6 * width))
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.self_attn, self.cross_attn = Attention(width, heads), Attention(width, heads, context)
        self.mlp = nn.Module()
        self.mlp.mlp = nn.Sequential(nn.Linear(width, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, width))

    def forward(self, x, time, context, angles):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.modulation + time).to(x.dtype).chunk(6)

        def norm(x, weight=None, bias=None):
            return F.layer_norm(x.float(), x.shape[-1:], weight, bias, 1e-6).to(x.dtype)

        x = x + self.self_attn(norm(x) * (1 + scale1) + shift1, angles=angles) * gate1
        x = x + self.cross_attn(norm(x, self.norm2.weight, self.norm2.bias), context)
        return x + self.mlp.mlp(norm(x) * (1 + scale2) + shift2) * gate2


class Transformer(nn.Module):
    """
    Says in which direction the finished latent lies: x is n x channels at the integer positions `places`. The rough
    shape has a position for every cell of a 16 x 16 x 16 grid, the other two networks work only where voxels are.
    """

    def __init__(self, in_channels, out_channels, model_channels, cond_channels, num_blocks, num_heads, mlp_ratio, **_):
        super().__init__()
        width = self.width = model_channels
        self.t_embedder = nn.Module()
        self.t_embedder.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.input_layer, self.out_layer = nn.Linear(in_channels, width), nn.Linear(width, out_channels)
        self.blocks = nn.ModuleList(Block(width, cond_channels, num_heads, int(width * mlp_ratio))
                                    for _ in range(num_blocks))
        self.pairs = width // num_heads // 2

    def angles(self, places):
        """Positions are told by turning pairs of values, a third of them by x, by y and by z."""
        third = self.pairs // 3
        speeds = 1 / 10000 ** (torch.arange(third, dtype=torch.float32, device=places.device) / third)
        angles = F.pad((places.float()[:, :, None] * speeds).flatten(1), (0, self.pairs - 3 * third))
        return torch.polar(torch.ones_like(angles), angles)[:, None]

    def forward(self, x, time, context, places):
        """time runs from 1000 (noise) to 0, context are the features of one photo."""
        speeds = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32, device=x.device) / 128)
        time = self.adaLN_modulation(self.t_embedder.mlp(torch.cat([(time * speeds).cos(), (time * speeds).sin()])))
        kind, angles = self.blocks[0].self_attn.to_out.weight.dtype, self.angles(places)
        y, time, context = self.input_layer(x).to(kind), time.to(kind), context.to(kind)
        for block in self.blocks:
            y = block(y, time, context, angles)
        y = y.to(x.dtype)
        return self.out_layer(F.layer_norm(y, y.shape[-1:]))


# --------------------------------------------------------------------------- from latents to voxels


class Grid:
    """
    Finds voxels by their position. `size` is the number of voxels along one edge of the whole cube. Places that are
    `sorted_` by x, y and z already save time and memory.
    """

    def __init__(self, places, size, sorted_=False):
        self.places, self.size, self.neighbours = places, size, None
        self.keys, self.order = (self.key(places), None) if sorted_ else self.key(places).sort()

    def key(self, places):
        return (places[..., 0].long() * self.size + places[..., 1]) * self.size + places[..., 2]

    def find(self, places):
        """The numbers of the voxels at these positions, -1 where there is none."""
        inside = ((places >= 0) & (places < self.size)).all(-1)
        keys = self.key(places)
        found = torch.searchsorted(self.keys, keys).clamp_(max=len(self.keys) - 1)
        return torch.where(inside & (self.keys[found] == keys), found if self.order is None else self.order[found], -1)

    def around(self, start, end):
        """The 27 voxels around each voxel, itself in the middle. Kept, unless there are too many voxels."""
        steps = torch.arange(-1, 2, device=self.places.device, dtype=self.places.dtype)
        steps = torch.cartesian_prod(steps, steps, steps)
        if len(self.places) > 4_000_000:
            return self.find(self.places[start:end, None] + steps)
        if self.neighbours is None:
            self.neighbours = torch.cat([self.find(part[:, None] + steps).int() for part in self.places.split(ROWS)])
        return self.neighbours[start:end].long()


class Convolution(nn.Module):
    """3 x 3 x 3, only from voxels to voxels. Empty neighbours count as zero."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.zeros(outputs, 3, 3, 3, inputs)), nn.Parameter(torch.zeros(outputs))

    def pieces(self, x, grid):
        """The result in pieces that need 128 MB each: (number of the first voxel, values)."""
        weight = self.weight.flatten(1).T
        rows = max((128 << 20) // (weight.shape[0] * x.element_size()), 1024)
        for start in range(0, len(x), rows):
            around = grid.around(start, start + rows)
            values = x[around.clamp(min=0)] * (around >= 0)[..., None]
            yield start, torch.addmm(self.bias, values.flatten(1), weight)

    def forward(self, x, grid):
        result = x.new_empty(len(x), len(self.bias))
        for start, values in self.pieces(x, grid):
            result[start:start + len(values)] = values
        return result


def by_rows(function, x):
    """function(x) for values that need no neighbours, written over x to save memory."""
    for part in x.split(ROWS):
        part.copy_(function(part))
    return x


class Refine(nn.Module):
    """Convolution and two layers for every single voxel (a ConvNeXt block)."""

    def __init__(self, width):
        super().__init__()
        self.norm, self.conv = nn.LayerNorm(width, eps=1e-6), Convolution(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))

    def forward(self, x, grid):
        return by_rows(lambda y: self.mlp(self.norm(y.float()).to(y.dtype)), self.conv(x, grid)).add_(x)


class Divide(nn.Module):
    """Cuts each voxel into eight and keeps those that `parts` names. The shape decoder decides that by itself."""

    def __init__(self, width, outputs, decides):
        super().__init__()
        self.outputs = outputs
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.conv1, self.conv2 = Convolution(width, 8 * outputs), Convolution(outputs, outputs)
        if decides:
            self.to_subdiv = nn.Linear(width, 8)

    def forward(self, x, grid, parts=None):
        if parts is None:
            parts = self.to_subdiv(x) > 0
        parent, part = (number.int() for number in parts.nonzero(as_tuple=True))
        fine = Grid(grid.places[parent] * 2 + torch.stack([part & 1, part >> 1 & 1, part >> 2], 1), 2 * grid.size)
        # The first convolution makes values for all eight parts. Only those of the kept ones are collected.
        y, z = x.new_empty(len(parent), self.outputs), by_rows(lambda z: F.silu(self.norm1(z.float()).to(z.dtype)),
                                                               x.clone())
        kept = F.pad(parts.sum(1).cumsum(0), (1, 0))                                     # up to each voxel
        for start, values in self.conv1.pieces(z, grid):
            some = slice(int(kept[start]), int(kept[start + len(values)]))
            y[some] = values.unflatten(1, (8, -1))[parent[some] - start, part[some]]
        del z, values
        grid.neighbours = None
        y = by_rows(lambda z: F.silu(F.layer_norm(z.float(), z.shape[-1:], eps=1e-6).to(z.dtype)), y)
        y = self.conv2(y, fine)
        # The old values go around the convolutions: an eighth of them to each part, repeated to fill the new width
        x = x.unflatten(1, (8, -1))
        for start in range(0, len(y), ROWS):
            some = slice(start, start + ROWS)
            y[some] += x[parent[some], part[some]].repeat_interleave(self.outputs // x.shape[-1], 1)
        return y, fine, parts


class Decoder(nn.Module):
    def __init__(self, model_channels, latent_channels, num_blocks, out_channels=7, pred_subdiv=True, **_):
        super().__init__()
        self.from_latent = nn.Linear(latent_channels, model_channels[0])
        self.blocks = nn.ModuleList()
        for i, (width, count) in enumerate(zip(model_channels, num_blocks)):
            level = [Refine(width) for _ in range(count)]
            if i < len(num_blocks) - 1:
                level.append(Divide(width, model_channels[i + 1], pred_subdiv))
            self.blocks.append(nn.ModuleList(level))
        self.output_layer = nn.Linear(model_channels[-1], out_channels)

    def forward(self, latent, places, size, parts=None, only_places=False, step=lambda: None):
        """
        latent: n x 32 at positions in a cube of `size`. Returns the values and the positions of voxels 16 times finer,
        and which parts of the voxels were kept in the four divisions. The surface decoder gets these `parts` from the
        shape decoder. step() is called after every block.
        """
        x, grid, kept = self.from_latent(latent), Grid(places, size), []
        x = x.to(self.output_layer.weight.dtype)
        for i, level in enumerate(self.blocks):
            for block in level:
                if isinstance(block, Divide):
                    torch.cuda.empty_cache()            # the next level needs pieces of another size, and most memory
                    x, grid, chosen = block(x, grid, parts and parts[i])
                    kept.append(chosen)
                else:
                    x = block(x, grid)
                step()
        if only_places:
            return grid.places
        return torch.cat([self.output_layer(F.layer_norm(y, y.shape[-1:])) for y in x.split(ROWS)]), grid, kept


def surface(values, grid):
    """
    Triangles between the voxels, as the original code makes them. The shape decoder says for every voxel where in it
    the surface lies, whether the surface cuts the three edges that end in its far corner, and how to split the
    four-sided faces. Each cut edge gets a face between the four voxels around it. See skin.py for a clean surface.
    """
    values = values.float()                                      # small numbers around zero decide about faces
    vertices = (grid.places + 2 * values[:, :3].sigmoid() - 0.5) / grid.size - 0.5
    split = F.softplus(values[:, 6])
    triangles = []
    for voxel, axis in zip(*(column.split(1 << 20) for column in (values[:, 3:6] > 0).nonzero(as_tuple=True))):
        face = grid.find(grid.places[voxel, None] + AROUND.to(values.device)[axis])
        face = face[(face >= 0).all(1)]
        weight = split[face]
        first = (weight[:, 0] * weight[:, 2] > weight[:, 1] * weight[:, 3])[:, None]
        triangles.append(torch.where(first, face[:, [0, 1, 2, 0, 2, 3]], face[:, [0, 1, 3, 3, 1, 2]]).int())
    return vertices, torch.cat(triangles).reshape(-1, 3)
