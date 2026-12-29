"""
Trellis UI - a clean surface from the voxels of TRELLIS.2.

The shape decoder says for every voxel which edges of the grid the surface cuts. Taken literally that is no clean
surface: some faces are missing, and in fur, hair and other places where the decoder is unsure it marks every edge,
which fills them with a lattice of inner walls. The official way out wraps a second skin around everything, on both
sides of every wall.

Here every corner of the grid around the surface is asked how much daylight it gets, that is, from how many directions
it can be seen. The surface then runs between light and dark. So it has one layer, looks outwards everywhere, and all
that nobody can see is gone. Its points are still exactly those of the decoder. Only thin sheets, like leaves and cloth,
get a back that the decoder does not give, and gaps are closed.

Light passes through glass. So what lies behind it stays, and the glass itself becomes a separate surface of one layer.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import itertools
import math

import torch
import torch.nn.functional as F

from mesh import ASIDE, connect
from trellis2 import AROUND, Grid

DIRECTIONS = 128                        # from which the object is looked at
DARK, BRIGHT = 0.005, 0.1               # daylight below and above is clear, between them the neighbours decide
SPOT = 0.002                            # glass with a smaller share of all voxels is a mistake
PIXEL = 0.6                             # of a voxel, below 0.7 no light gets through a closed wall
THICK = 0.75                            # of a voxel: sheets without thickness get a back this far behind the front
PART = 1 << 21                          # so many corners, faces or voxels at a time, to save memory


def _sheets():
    """
    For each of the 256 patterns of dark corners of a voxel (first index) and each of its 12 edges: the number of the
    sheet of the surface that cuts this edge, or -1. Up to four sheets pass through one voxel, for example the front
    and the back of a thin plate, and each gets a point of its own. Edge = 4 * axis + 2 * u + v, where u and v are the
    places on the next two axes. Also returns the number of sheets of each pattern.
    """
    def corner(axis, along, u, v):
        place = [0, 0, 0]
        place[axis], place[(axis + 1) % 3], place[(axis + 2) % 3] = along, u, v
        return place[0] | place[1] << 1 | place[2] << 2

    ends = [(corner(axis, 0, u, v), corner(axis, 1, u, v)) for axis in range(3) for u in (0, 1) for v in (0, 1)]
    number = {frozenset(pair): i for i, pair in enumerate(ends)}
    squares = [[corner(axis, side, u, v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
               for axis in range(3) for side in (0, 1)]
    table, counts = torch.full((256, 12), -1), torch.zeros(256, dtype=torch.long)
    for pattern in range(256):
        dark, leader = [pattern >> i & 1 for i in range(8)], list(range(12))

        def find(edge):
            return edge if leader[edge] == edge else find(leader[edge])

        for ring in squares:                          # cut edges on the same side of the voxel belong together
            sides = [number[frozenset((ring[i - 1], ring[i]))] for i in range(4)]             # side i ends in corner i
            cut = [i for i in range(4) if dark[ring[i - 1]] != dark[ring[i]]]
            if len(cut) == 2:
                leader[find(sides[cut[0]])] = find(sides[cut[1]])
            elif len(cut) == 4:                       # two dark corners across: joined, so that thin parts do not break
                for i in range(4):
                    if not dark[ring[i]]:
                        leader[find(sides[i])] = find(sides[(i + 1) % 4])
        cut = [i for i, (a, b) in enumerate(ends) if dark[a] != dark[b]]
        names = sorted({find(i) for i in cut})
        counts[pattern] = len(names)
        for i in cut:
            table[pattern, i] = names.index(find(i))
    return table, counts


def _repair(grid, cut, rounds=4):
    """
    Single mistakes of the decoder. A closed surface cuts an even number of the four edges of every square of the grid.
    An edge whose four squares nearly all have an odd number is marked wrongly, or was forgotten.
    """
    steps = torch.eye(3, dtype=grid.places.dtype, device=cut.device)

    def marked(places, axis):
        found = grid.find(places)
        return (found >= 0) & cut[found.clamp(min=0), axis]

    for _ in range(rounds):
        odd = torch.zeros_like(cut, dtype=torch.int8)
        for a in range(3):
            for b in range(3):
                if a != b:                            # the squares on both sides of edge a in direction b
                    for places in (grid.places, grid.places + steps[b]):
                        odd[:, a] += (marked(places, a) ^ marked(places, b) ^ marked(places - steps[b], a)
                                      ^ marked(places - steps[a], b))
        cut = cut ^ (odd >= 3)
    return cut


def glass(surface, grid):
    """
    Which voxels are glass, water and the like. surface: colour, metal, roughness and opacity of every voxel. The
    opacity alone does not tell, because TRELLIS.2 lowers it for fur, hair and leaves as well. But these are rough.
    """
    clear = (surface[:, 5] < 0.9) & (surface[:, 4] < 0.35)
    chosen = clear.nonzero()[:, 0]
    if len(chosen) < SPOT * len(clear):
        return torch.zeros_like(clear)
    some, pairs = Grid(grid.places[chosen], grid.size), []
    for way in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)):
        found = some.find(some.places + torch.tensor(way, device=clear.device, dtype=some.places.dtype))
        here = (found >= 0).nonzero()[:, 0]
        pairs.append(torch.stack([here, found[here]]).cpu())
    _, spot = connect(*torch.cat(pairs, 1).numpy(), len(chosen))
    spot = torch.from_numpy(spot).long()
    clear[chosen] = (torch.bincount(spot)[spot] >= SPOT * len(clear)).to(clear.device)
    return clear


def _squares(grid, cut, axis):
    """The middles of the cut edges along an axis that have a voxel on all four sides."""
    found = []
    for some in cut[:, axis].nonzero()[:, 0].split(PART):
        places = grid.places[some]
        whole = (grid.find(places[:, None] + AROUND.to(cut.device)[axis]) >= 0).all(1)
        found.append(places[whole].float() + 1)
    found = torch.cat(found)
    found[:, axis] -= 0.5
    return found


def _daylight(corners, grid, cut, directions, step):
    """
    The share of directions from which every corner can be seen. The light is blocked by a square of one voxel across
    every cut edge. For each direction, the distance of the closest square is drawn into a picture. Seen from there,
    all squares across an axis have the same shape, so even many millions of them are drawn quickly.
    """
    device, middle, far = cut.device, grid.size / 2, float("inf")
    squares = [_squares(grid, cut, axis) - middle for axis in range(3)]
    reach = max((float(some.norm(dim=1).max()) for some in squares if len(some)), default=0) + 3
    pixels = math.ceil(2 * reach / PIXEL)                                              # width and height of the picture
    light = torch.zeros(len(corners), device=device)
    for i in range(directions):
        # Evenly spread directions: a spiral from pole to pole
        z, turn = 1 - (2 * i + 1) / directions, math.pi * (1 + 5 ** 0.5) * (i + 0.5)
        ahead = torch.tensor([math.cos(turn) * math.sqrt(1 - z * z), math.sin(turn) * math.sqrt(1 - z * z), z])
        side = torch.linalg.cross(ahead, torch.tensor([0.0, 0.0, 1.0] if abs(z) < 0.9 else [1.0, 0.0, 0.0]))
        side = side / side.norm()
        view = torch.stack([side / PIXEL, torch.linalg.cross(side, ahead) / PIXEL, ahead], 1)
        closest = torch.full((pixels * pixels,), far, device=device)
        for axis, all_ in enumerate(squares):
            (a, b, along), (c, d, along_) = (view[(axis + k) % 3].tolist() for k in (1, 2))    # its sides
            area, wide, high = a * d - b * c, (abs(a) + abs(c)) / 2, (abs(b) + abs(d)) / 2
            if abs(area) < 1e-3:                                                       # seen from the side
                continue
            for some in all_.split(PART):
                x, y, z = (some @ view.to(device)).unbind(1)
                x, y = x + pixels / 2 - 0.5, y + pixels / 2 - 0.5                      # pixel k has its middle at k
                left, low = (x - wide).ceil(), (y - high).ceil()
                for column in range(int(2 * wide) + 1):
                    for row in range(int(2 * high) + 1):
                        right, up = left + column - x, low + row - y
                        u, v = (right * d - up * c) / area, (up * a - right * b) / area
                        inside = (u.abs() <= 0.5) & (v.abs() <= 0.5)
                        closest.scatter_reduce_(0, (low.long() + row) * pixels + left.long() + column,
                                                torch.where(inside, z + u * along + v * along_, far), "amin")
        for some, sum_ in zip(corners.split(PART), light.split(PART)):
            x, y, z = ((some - middle) @ view.to(device)).unbind(1)
            pixel = [(place + pixels / 2).long().clamp(0, pixels - 1) for place in (x, y)]
            sum_ += z < closest[pixel[1] * pixels + pixel[0]] - 0.05
        step()
    return light / directions


def _outside(light, near, sign):
    """
    Which corners belong to the outside. near: the six neighbours of every corner, sign: whether the surface lies
    between (-1) or not (1).
    """
    # Clear corners are 1 (light) or -1 (dark). The others take what their neighbours say, until it settles.
    side = ((light - 0.03) / 0.03).clamp(-1, 1)
    side[light < DARK], side[light >= BRIGHT] = -1, 1
    unsure = ((light >= DARK) & (light < BRIGHT)).nonzero()[:, 0]
    around, votes = near[unsure].clamp(min=0).long(), sign[unsure].float()
    for _ in range(60):
        side[unsure] = (side[around] * votes).sum(1) / votes.abs().sum(1).clamp(min=1)
    bright = side > 0
    del around, votes, side

    # A thin sheet has light on both sides. Its darker side becomes solid, one voxel thick.
    for k in (0, 2, 4):
        first, both = near[:, k].long(), sign[:, k] < 0
        both = (both & bright & bright[first.clamp(min=0)]).nonzero()[:, 0]
        first = first[both]
        darker = light[both] < light[first]
        bright[both[darker]], bright[first[~darker]] = False, False

    # Holes, slits and dents one voxel wide are gaps in what the decoder said
    for _ in range(3):
        bright &= sum((~bright[column.clamp(min=0).long()] & (column >= 0)).to(torch.int8)
                      for column in near.unbind(1)) < 4
    return bright


def _level(vertices, faces, known, places, size):
    """
    Move the points that the decoder did not give. Placed by the grid alone, they form stairs. These are the backs of
    thin sheets and gaps, so the decoder has points nearby. Along their normal, the new points go to the same height in
    a gap, and to a fixed distance behind them on a back.
    """
    a, b, c, d = (vertices[faces[:, k]] for k in range(4))
    across, normals = torch.linalg.cross(c - a, d - b), torch.zeros_like(vertices)
    del a, b, c, d
    for k in range(4):
        normals.index_add_(0, faces[:, k], across)
    normals = F.normalize(normals, eps=1e-20)
    source, front = known.nonzero()[:, 0], Grid(places[known], size, sorted_=True)
    for some in (~known).nonzero()[:, 0].split(PART):
        middle, normal = torch.zeros(2, len(some), 3, device=vertices.device)
        share = torch.zeros(len(some), device=vertices.device)
        for way in itertools.product((-1, 0, 1), repeat=3):
            found = front.find(places[some] + torch.tensor(way, dtype=places.dtype, device=places.device))
            there, found = found >= 0, source[found.clamp(min=0)]
            middle += vertices[found] * there[:, None]
            normal += normals[found] * there[:, None]
            share += there
        middle, normal = middle / share.clamp(min=1)[:, None], F.normalize(normal, eps=1e-20)
        behind = (normal * normals[some]).sum(1) < 0
        height = ((vertices[some] - middle) * normal).sum(1)
        vertices[some] += ((behind * -THICK / size - height) * (share > 0))[:, None] * normal
    return vertices


def _surface(values, grid, cut, points, near, bright, clear=None, open_=None):
    """
    One face for every edge between a light and a dark corner. With `clear` only those that touch glass and have no
    solid thing (corners that are not `open_`) behind them.
    """
    device, size, corners = values.device, grid.size, points.places
    ends, axes, inwards = [], [], []
    for axis in range(3):
        start = near[:, 2 * axis].long()
        change = (start >= 0) & (bright[start.clamp(min=0)] != bright)
        if clear is not None:
            change &= open_ & open_[start.clamp(min=0)]
        end = change.nonzero()[:, 0]
        ends.append(end)
        axes.append(torch.full_like(end, axis))
        inwards.append(bright[start[end]])
    end, axis, inwards = torch.cat(ends), torch.cat(axes), torch.cat(inwards)
    del ends, axes, start, change
    offset = AROUND.to(device)[axis]                                                   # face x 4 voxels x 3
    voxels = corners[end, None] - 1 + offset
    if clear is not None:
        found = grid.find(voxels)
        touches = ((found >= 0) & clear[found.clamp(min=0)]).any(1)
        end, axis, inwards, offset, voxels = (part[touches] for part in (end, axis, inwards, offset, voxels))
    keys, which = torch.unique(grid.key(voxels), return_inverse=True)
    del voxels
    places = torch.stack([keys // size ** 2, keys // size % size, keys % size], 1).to(corners.dtype)
    pattern = torch.zeros(len(places), dtype=torch.long, device=device)
    complete = torch.ones(len(places), dtype=torch.bool, device=device)
    for i in range(8):
        found = points.find(places + torch.tensor([i & 1, i >> 1 & 1, i >> 2], dtype=corners.dtype, device=device))
        complete &= found >= 0
        pattern |= ((found >= 0) & ~bright[found.clamp(min=0)]).long() << i
    table, counts = (part.to(device) for part in _sheets())
    count = counts[pattern]
    before = count.cumsum(0) - count
    u, v = (1 - offset.gather(2, ((axis + k) % 3)[:, None, None].expand(-1, 4, 1))[..., 0] for k in (1, 2))
    faces = before[which] + table[pattern[which], (axis[:, None] * 4 + u * 2 + v).long()]
    whole = complete[which].all(1)                                                     # not where the corners end
    unit = torch.eye(3, device=device)
    faces, inwards, middles = faces[whole], inwards[whole], corners[end[whole]] - 0.5 * unit[axis[whole]]
    del u, v, which, offset

    faces = torch.where(inwards[:, None], faces, faces.flip(1))

    # Points: those of the decoder, or the middle of the faces around them if it did not put the surface there
    owner = grid.find(corners[end[whole]] - 1)
    told = ((owner >= 0) & cut[owner.clamp(min=0), axis[whole]]).float()
    home = torch.repeat_interleave(torch.arange(len(places), device=device), count)
    used, faces = torch.unique(faces, return_inverse=True)
    places = places[home[used]]
    voxel = grid.find(places)
    total, share, agreed = torch.zeros(len(used), 3, device=device), *torch.zeros(2, len(used), device=device)
    for k in range(4):
        total.index_add_(0, faces[:, k], middles)
        share.index_add_(0, faces[:, k], torch.ones_like(told))
        agreed.index_add_(0, faces[:, k], told)
    decoded, known = values[voxel.clamp(min=0)].float(), (voxel >= 0) & (2 * agreed >= share)
    vertices = torch.where(known[:, None], places + 2 * decoded[:, :3].sigmoid() - 0.5, total / share[:, None])
    vertices = _level(vertices / size - 0.5, faces, known, places, size)
    split = torch.where(known, F.softplus(decoded[:, 6]), 1.0)
    first = (split[faces[:, 0]] * split[faces[:, 2]] > split[faces[:, 1]] * split[faces[:, 3]])[:, None]
    triangles = torch.where(first, faces[:, [0, 1, 2, 0, 2, 3]], faces[:, [0, 1, 3, 3, 1, 2]]).reshape(-1, 3)
    return vertices, triangles.int(), voxel


def skin(values, grid, clear=None, directions=DIRECTIONS, step=lambda done, count: None):
    """
    values: the 7 numbers of the shape decoder for every voxel, clear: which voxels are glass. Returns the points of
    the surface in a cube from -0.5 to 0.5, its triangles, and for every point the voxel it comes from, or -1 where the
    decoder had left a gap. Glass comes last and stands beside the rest, by ASIDE along x.
    """
    device, size = values.device, grid.size
    cut = _repair(grid, values[:, 3:6] > 0)

    # The corners of all voxels that contain surface, and of their neighbours
    wide = size + 3                                                                    # room for one step outwards
    keys = ((grid.places[:, 0].long() + 1) * wide + grid.places[:, 1] + 1) * wide + grid.places[:, 2] + 1
    for steps in (torch.arange(-1, 2), torch.arange(0, 2)):
        for unit in (wide * wide, wide, 1):                                            # x, y and z one after the other
            keys = torch.unique(torch.cat([keys + int(step_) * unit for step_ in steps]))
    corners = torch.stack([keys // wide ** 2, keys // wide % wide, keys % wide], 1).to(grid.places.dtype) - 1
    corners = corners[((corners >= 0) & (corners <= size)).all(1)]
    del keys
    torch.cuda.empty_cache()                                                           # here and below: large leftovers
    points, units = Grid(corners, size + 1, sorted_=True), torch.eye(3, dtype=corners.dtype, device=device)
    near = torch.empty(len(corners), 6, dtype=torch.int32, device=device)              # the six neighbours of a corner
    for some, found in zip(corners.split(PART), near.split(PART)):
        for k in range(6):
            found[:, k] = points.find(some + (2 * (k % 2) - 1) * units[k // 2])

    def outside(cut, part):
        """The corners outside of all that blocks the light, here the surface at the edges that `cut` names."""
        done = itertools.count(1 + part * directions)
        light = _daylight(corners, grid, cut, directions, lambda: step(next(done), passes * directions))
        sign = torch.ones(len(corners), 6, dtype=torch.int8, device=device)            # the surface is between: -1
        for some, found, result in zip(corners.split(PART), near.split(PART), sign.split(PART)):
            for k in range(6):
                owner = grid.find(some + k % 2 * units[k // 2] - 1)                    # edges belong to their far end
                result[(owner >= 0) & cut[owner.clamp(min=0), k // 2], k] = -1
            result[found < 0] = 0
        bright = _outside(light, near, sign)
        torch.cuda.empty_cache()
        return bright

    passes = 1 if clear is None or not clear.any() else 2
    bright = outside(cut, 0)
    if passes == 1:
        return _surface(values, grid, cut, points, near, bright)
    solid = cut.clone()                                                                # all edges but those in glass
    for voxel, axis in zip(*(column.split(PART) for column in cut.nonzero(as_tuple=True))):
        around = grid.find(grid.places[voxel, None] + AROUND.to(device)[axis])
        solid[voxel, axis] = ((around >= 0) & ~clear[around.clamp(min=0)]).any(1)
    open_ = outside(solid, 1)
    parts = [_surface(values, grid, solid, points, near, open_)]
    torch.cuda.empty_cache()
    parts.append(_surface(values, grid, cut, points, near, bright, clear, open_))
    parts[1][0][:, 0] += ASIDE
    parts[1][1].add_(len(parts[0][0]))
    return tuple(torch.cat(pair) for pair in zip(*parts))
