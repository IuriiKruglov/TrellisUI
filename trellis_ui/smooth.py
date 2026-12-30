"""
Trellis UI - round shapes instead of flat facets, and simple fur, for the raw models of TRELLIS.2.

TRELLIS.2 builds round things the way a low-poly model does: a soft cushion becomes a grid of flat facets with weak
kinks between them. More triangles only copy the facets more exactly. Here they are rounded, everything else stays.
What tells them apart: the kinks of a round shape all bend the same way, while details like wrinkles, seams and rivets
bend to and fro, and hard edges bend much more. So this measures around every vertex how much the surface bends, and
how much of that takes itself back. Then the normals are smoothed as far as that allows, and the vertices follow them.

Fur comes as thousands of strands, two or three voxels thick. No model of a sensible size can keep them, a reduced one
is full of holes. Fur is what bends that much everywhere and grows on something, that tells it from leaves and wires.
skin.py closes it, and here it is combed: smoothed until a soft cover remains.

All lengths are in voxels, all angles in degrees.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from mesh import ASIDE

WINDOW = 5                              # the bending is measured within about this distance
SHARE = 0.22                            # a kink is spread over this share of the radius of the curve
REACH = 16                              # but never wider than this
EDGE = 2, 4                             # bending per voxel from which a kink stays a bit, and as it is
DETAIL = 0.45, 0.9                      # the same for bending to and fro
MOST = 2                                # no vertex moves further

BLOCK = 4                               # fur is found in blocks of this size
WIDE, CLOSE = 9, 5                      # blocks, the width of the cube around each of them that is looked at
CORE = 16                               # mean bending per voxel that only fur, leaves and wires have
THICK, NEAR = 3, 8                      # but fur grows on a body: within 8 blocks, a cube of 3 blocks fits into it
FIRST, SPOT = 0.006, 0.002              # shares of the surface: cores of the largest spot of fur, and of all others
PART = 0.15                             # share of a spot that is its core
FUR = 10, 14                            # around a core: the bending where fur begins, and where all is fur
SURE = 0.7                              # gaps are closed where there is more fur than this
HOLE = 24                               # holes in fur up to this width are closed
GAP = 6                                 # radius of the ball that closes the gaps between strands
COMB = 6                                # how far fur is smoothed
STRAY = 400                             # loose parts of fur with a smaller surface are removed

MANY = 8_000_000                        # vertices: from here on, saving memory comes first


class Net:
    """
    The neighbours of all vertices of a mesh. `slices` has for k = 0, 1, 2... the vertices with a k-th neighbour, and
    these neighbours. No vertex is twice in the same slice, so sums over neighbours do not depend on the order.
    """

    def __init__(self, faces, count):
        keys = torch.unique(torch.cat([faces[:, a].long() * count + faces[:, b]
                                       for a, b in itertools.permutations(range(3), 2)]))
        start, end = keys // count, keys % count
        del keys
        if count > MANY:                                                               # half the size, but slower
            start, end = start.int(), end.int()
        self.number = torch.bincount(start, minlength=count)
        first = (self.number.cumsum(0) - self.number).int()
        rank = torch.arange(len(start), device=faces.device, dtype=torch.int32) - first[start]
        self.slices = [(start[rank == k], end[rank == k]) for k in range(int(self.number.max()) if count else 0)]

    def sum(self, values, weights=None):
        """The sum over all neighbours, with a list of weights for every slice if there are any."""
        result = torch.zeros_like(values)
        for k, (some, near) in enumerate(self.slices):
            part = values[near]
            if weights is not None:
                part *= weights[k] if values.dim() == 1 else weights[k][:, None]
            result[some] += part
        return result

    def average(self, values, rounds):
        """Every value becomes the mean of itself and its neighbours, and again. Reaches sqrt(rounds / 2) far."""
        share = 1 / (1 + self.number)
        for _ in range(rounds):
            values = (values + self.sum(values)) * (share if values.dim() == 1 else share[:, None])
        return values

    def solve(self, pull, hold, weights, free, rounds=300, exact=1e-3):
        """
        How far every vertex moves (n or n x 3 numbers) if `pull` drags it, a spring of strength `hold` keeps it where
        it is, and others with these weights tie it to its neighbours. Only `free` vertices move. Conjugate gradients.
        """
        total = hold.clone()
        for (some, _), weight in zip(self.slices, weights):
            total[some] += weight
        if pull.dim() > 1:
            total, free = total[:, None], free[:, None]
        result, rest = torch.zeros_like(pull), pull * free
        way = rest * free / total
        energy = first = (rest * way).sum(0)
        for _ in range(rounds):
            if energy.sum() <= exact ** 2 * first.sum():
                break
            force = (total * way - self.sum(way, weights)) * free
            step = energy / (way * force).sum(0).clamp(min=1e-30)
            result += step * way
            rest -= step * force
            better = rest * free / total
            before, energy = energy, (rest * better).sum(0)
            way = better + energy / before.clamp(min=1e-30) * way
        return result


def _normals(vertices, faces):
    a, b, c = (vertices[faces[:, k].long()] for k in range(3))
    across, normals = torch.linalg.cross(b - a, c - a), torch.zeros_like(vertices)
    for k in range(3):
        normals.index_add_(0, faces[:, k].long(), across)
    return F.normalize(normals, eps=1e-20)


def _bending(vertices, normals, net):
    """How much the surface bends around every vertex, per voxel, and how much of that takes itself back."""
    normals = F.normalize(net.average(normals, 3), eps=1e-20)
    # Curvature in all directions at once: a symmetrical 3 x 3 matrix, of which 6 numbers are enough
    device, row, column = vertices.device, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    twice = torch.tensor([1, 1, 1, 2, 2, 2], device=device)
    bend, size = torch.zeros(len(vertices), 6, device=device), torch.zeros(len(vertices), device=device)
    for some, near in net.slices:
        way, turn = vertices[near] - vertices[some], normals[near] - normals[some]
        bend[some] += (turn[:, row] * way[:, column] + turn[:, column] * way[:, row]) / 2
        size[some] += (way ** 2).sum(1) / 2
    bend *= math.degrees(1) / size.clamp(min=1e-3)[:, None]

    def amount(some):
        return (some ** 2 * twice).sum(1).sqrt()

    around = net.average(torch.cat([bend, amount(bend)[:, None]], 1), 2 * WINDOW ** 2)
    return around[:, 6], around[:, 6] - amount(around[:, :6])


def round_off(vertices, faces, net, size):
    """Returns the vertices of a model in a cube of size 1, made of `size` voxels, with rounded facets."""
    places = vertices * size
    normals = _normals(places, faces)
    bend, detail = _bending(places, normals, net)
    reach = (SHARE * math.degrees(1) / bend.clamp(min=0.05)).clamp(max=REACH)
    for some, (low, high) in ((bend, EDGE), (detail, DETAIL)):
        reach *= ((high - some) / (high - low)).clamp(0, 1)
    del bend, detail
    free = reach > 0.3

    # The normals: every one is drawn towards those around it
    weights = [(reach[some] ** 2 + reach[near] ** 2) / 2 for some, near in net.slices]
    pull = net.sum(normals, weights)
    for (some, _), weight in zip(net.slices, weights):
        pull[some] -= weight[:, None] * normals[some]
    normals = F.normalize(normals + net.solve(pull, torch.ones_like(reach), weights, free), eps=1e-20)

    # The heights: the way to every neighbour has to be across the mean of both normals
    pull = torch.zeros_like(reach)
    for some, near in net.slices:
        pull[some] += ((places[near] - places[some]) * F.normalize(normals[some] + normals[near], eps=1e-20)).sum(1)
    weights = [torch.ones(len(some), device=reach.device) for some, _ in net.slices]
    height = net.solve(pull, 0.25 / reach.clamp(min=1) ** 2, weights, free).clamp(-MOST, MOST)
    return vertices + height[:, None] / size * normals


def find_fur(vertices, faces, net, size, body):
    """
    Where a model has fur: a cube of numbers from 0 (none) to 1, one for each block of BLOCK voxels. None without any.
    body: the share of every block that is inside of the model.
    """
    places = vertices * size
    normals = F.normalize(net.average(_normals(places, faces), 1), eps=1e-20)
    turn, way = torch.zeros(2, len(vertices), device=vertices.device)
    for some, near in net.slices:
        turn[some] += (normals[near] - normals[some]).norm(dim=1)
        way[some] += (places[near] - places[some]).norm(dim=1)
    bend = (turn / way.clamp(min=0.1) * math.degrees(1)).cpu().numpy()
    solid = (vertices[:, 0] < ASIDE / 2).cpu().numpy()                                 # glass has no fur
    count = size // BLOCK + 1
    block = _block(vertices, size).cpu().numpy()[solid]

    def around(weights, area):
        total = np.bincount(block, weights[solid], count ** 3).reshape(count, count, count)
        return ndimage.uniform_filter(total.astype(np.float32), area, mode="constant") * area ** 3

    def mean(area):
        some = around(np.ones_like(bend), area)
        return around(bend, area) / np.maximum(some, 1) * (some > (area * BLOCK) ** 2 / 3)

    wide = mean(WIDE)
    thick = ndimage.uniform_filter(body.cpu().numpy(), THICK, mode="constant") > 0.97
    grown = ndimage.maximum_filter(thick, 2 * NEAR + 1).ravel()[block]
    spots, number = ndimage.label(wide > sum(FUR) / 2)
    own, core = spots.ravel()[block], wide.ravel()[block] > CORE
    all_, cores, fur = (np.bincount(own, some, number + 1) for some in (np.ones_like(core), core, core & grown))
    good = (fur > SPOT * len(own)) & (fur > PART * all_) & (fur > cores / 2)
    good[0] = False
    if not (good & (fur > FIRST * len(own))).any():
        return None
    # The wide look is sure whether there is fur, the close one where it ends
    fur = ndimage.binary_dilation(good[spots], iterations=WIDE // 2) * (wide + mean(CLOSE)) / 2
    fur = ndimage.grey_closing(((fur - FUR[0]) / (FUR[1] - FUR[0])).clip(0, 1), 3)              # without tiny islands
    return torch.from_numpy(fur).to(vertices.device)


def _block(vertices, size):
    """The number of the block that every vertex is in."""
    count = size // BLOCK + 1
    x, y, z = ((vertices + 0.5) * size / BLOCK).long().clamp(0, count - 1).unbind(1)
    return (x * count + y) * count + z


def comb(vertices, net, fur, size):
    """Smooth the fur. Returns the vertices, and for each of them how much fur is there."""
    amount = net.average(fur.flatten()[_block(vertices, size)] * (vertices[:, 0] < ASIDE / 2), 8)
    reach = COMB * amount
    weights = [(reach[some] ** 2 + reach[near] ** 2) / 2 for some, near in net.slices]
    pull = net.sum(vertices, weights)
    for (some, _), weight in zip(net.slices, weights):
        pull[some] -= weight[:, None] * vertices[some]
    return vertices + net.solve(pull, torch.ones_like(reach), weights, reach > 0.3), amount


def improve(shell, vertices, faces, facets, fur):
    """
    Smooth the surface of a shell. Returns its vertices with rounded `facets` if they are wanted. If it has fur and that
    is wanted simple: also the vertices and faces of the same model with a soft cover, and for every vertex the area up
    to which loose parts are stray hair. Otherwise None.
    """
    size = shell.grid.size
    body = shell.body(BLOCK) if fur else None
    with shell.away():
        net = Net(faces, len(vertices))
        where = find_fur(vertices, faces, net, size, body) if fur else None
        if facets:
            vertices = round_off(vertices, faces, net, size)
        del net
    if where is None or not (where > SURE).any():
        return vertices, None
    shell.fill(where > SURE, BLOCK, HOLE, GAP)
    cover, faces, _ = shell.surface()
    with shell.away():
        net = Net(faces, len(cover))
        cover, hair = comb(cover, net, where, size)
        if facets:
            cover = round_off(cover, faces, net, size)
        del net
    return vertices, (cover, faces, hair * STRAY / size ** 2)
