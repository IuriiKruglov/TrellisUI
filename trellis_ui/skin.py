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

Fur is closed if smooth.py asks for it. Then no light falls through holes in it, so that nobody looks between the hairs.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import contextlib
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
BEAMS = 64                              # from so many directions, light falls on fur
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


def _views(count, pixel):
    """
    Evenly spread directions, on a spiral from pole to pole. For each a matrix that turns places into the column and
    the row of a picture with pixels of this size, and the distance.
    """
    for i in range(count):
        z, turn = 1 - (2 * i + 1) / count, math.pi * (1 + 5 ** 0.5) * (i + 0.5)
        ahead = torch.tensor([math.cos(turn) * math.sqrt(1 - z * z), math.sin(turn) * math.sqrt(1 - z * z), z])
        side = torch.linalg.cross(ahead, torch.tensor([0.0, 0.0, 1.0] if abs(z) < 0.9 else [1.0, 0.0, 0.0]))
        side = side / side.norm()
        yield torch.stack([side / pixel, torch.linalg.cross(side, ahead) / pixel, ahead], 1)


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
    for view in _views(directions, PIXEL):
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


def _surface(values, grid, cut, points, bright, clear=None, open_=None):
    """
    One face for every edge between a light and a dark corner. With `clear` only those that touch glass and have no
    solid thing (corners that are not `open_`) behind them.
    """
    device, size, corners = values.device, grid.size, points.places
    ends, axes, inwards = [], [], []
    unit = torch.eye(3, dtype=corners.dtype, device=device)
    for axis in range(3):
        start = torch.cat([points.find(some - unit[axis]) for some in corners.split(PART)])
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


def _spread(heights, width):
    """The largest number in a square of `width` pixels around every pixel."""
    side = width // 2
    return F.max_pool2d(F.max_pool2d(heights, (width, 1), 1, (side, 0)), (1, width), 1, (0, side))


def _flood(heights, width, rounds=200):
    """
    Fill the holes in a landscape up to the lowest point of their rim. Valleys that are open at one end stay, and so
    does all that is wider than `width` pixels. Cracks up to three pixels wide next to a hole are filled as well.
    """
    ground, water = (-_spread(-_spread(heights, side), side) for side in (3, width))
    for k in range(rounds):                                                            # the water runs off
        lower = torch.maximum(-_spread(-water, 3), ground)
        if k % 10 == 9 and torch.equal(lower, water):
            break
        water = lower
    return torch.where(_spread((water > ground).float(), 7) > 0, water, heights)


def _grow(solid, corners):
    """The cells of a block that are solid or have a solid neighbour: one of 6, or with `corners` one of 26."""
    result = solid
    for axis in range(3):
        source, last = result if corners else solid, solid.shape[axis] - 1
        result = result.clone()
        result.narrow(axis, 1, last).logical_or_(source.narrow(axis, 0, last))
        result.narrow(axis, 0, last).logical_or_(source.narrow(axis, 1, last))
    return result


def _close(solid, steps):
    """The solid with everything that a ball with this radius cannot reach from outside. Six and 26 in turns: a ball."""
    for step in range(steps):
        solid = _grow(solid, step % 2)
    solid = ~solid
    for step in range(steps):
        solid = _grow(solid, step % 2)
    return ~solid


def _guess(solid, known):
    """Cells away from the surface are not known. Along two axes, they are what most of the next known cells are."""
    votes = torch.zeros_like(solid, dtype=torch.int8)
    for axis in (1, 2):
        place = torch.arange(1, solid.shape[axis] + 1, dtype=torch.int16, device=solid.device)
        place = place.view([-1 if k == axis else 1 for k in range(3)])
        for turned in (False, True):
            state, sure = (part.flip(axis) if turned else part for part in (solid, known))
            last = torch.where(sure, place * 2 + state, 0).cummax(axis).values              # the last known cell so far
            vote = torch.where(last > 0, (last & 1) * 2 - 1, 0).to(torch.int8)
            votes += vote.flip(axis) if turned else vote
    return torch.where(known, solid, votes > 0)


class Shell:
    """
    Knows for every corner of the grid around the surface whether it is outside of the model.
    values: the 7 numbers of the shape decoder for every voxel, clear: which voxels are glass.
    """

    def __init__(self, values, grid, clear=None, directions=DIRECTIONS, step=lambda done, count: None):
        device, size = values.device, grid.size
        cut = _repair(grid, values[:, 3:6] > 0)

        # The corners of all voxels that contain surface, and of their neighbours
        wide = size + 3                                                                # room for one step outwards
        keys = ((grid.places[:, 0].long() + 1) * wide + grid.places[:, 1] + 1) * wide + grid.places[:, 2] + 1
        for steps in (torch.arange(-1, 2), torch.arange(0, 2)):
            for unit in (wide * wide, wide, 1):                                        # x, y and z one after the other
                keys = torch.unique(torch.cat([keys + int(step_) * unit for step_ in steps]))
        corners = torch.stack([keys // wide ** 2, keys // wide % wide, keys % wide], 1).to(grid.places.dtype) - 1
        corners = corners[((corners >= 0) & (corners <= size)).all(1)]
        del keys
        torch.cuda.empty_cache()                                                       # here and below: large leftovers
        points, units = Grid(corners, size + 1, sorted_=True), torch.eye(3, dtype=corners.dtype, device=device)
        near = torch.empty(len(corners), 6, dtype=torch.int32, device=device)          # the six neighbours of a corner
        for some, found in zip(corners.split(PART), near.split(PART)):
            for k in range(6):
                found[:, k] = points.find(some + (2 * (k % 2) - 1) * units[k // 2])

        def outside(cut, part):
            """The corners outside of all that blocks the light, here the surface at the edges that `cut` names."""
            done = itertools.count(1 + part * directions)
            light = _daylight(corners, grid, cut, directions, lambda: step(next(done), passes * directions))
            sign = torch.ones(len(corners), 6, dtype=torch.int8, device=device)        # the surface is between: -1
            for some, found, result in zip(corners.split(PART), near.split(PART), sign.split(PART)):
                for k in range(6):
                    owner = grid.find(some + k % 2 * units[k // 2] - 1)                # edges belong to their far end
                    result[(owner >= 0) & cut[owner.clamp(min=0), k // 2], k] = -1
                result[found < 0] = 0
            bright = _outside(light, near, sign)
            torch.cuda.empty_cache()
            return bright

        passes = 1 if clear is None or not clear.any() else 2
        bright = outside(cut, 0)
        self.values, self.grid, self.points = values, grid, points
        self.cut, self.open, self.clear, self.glass = cut, bright, clear, None
        if passes == 2:
            solid = cut.clone()                                                        # all edges but those in glass
            for voxel, axis in zip(*(column.split(PART) for column in cut.nonzero(as_tuple=True))):
                around = grid.find(grid.places[voxel, None] + AROUND.to(device)[axis])
                solid[voxel, axis] = ((around >= 0) & ~clear[around.clamp(min=0)]).any(1)
            self.cut, self.open, self.glass = solid, outside(solid, 1), (cut, bright)

    def surface(self):
        """
        Returns the points of the surface in a cube from -0.5 to 0.5, its triangles, and for every point the voxel it
        comes from, or -1 where the decoder had left a gap. Glass comes last and stands beside the rest, by ASIDE
        along x.
        """
        solid = _surface(self.values, self.grid, self.cut, self.points, self.open)
        torch.cuda.empty_cache()
        if not self.glass:
            return solid
        vertices, faces, voxel = _surface(self.values, self.grid, self.glass[0], self.points, self.glass[1], self.clear,
                                          self.open)
        vertices[:, 0] += ASIDE
        return tuple(torch.cat(pair) for pair in zip(solid, (vertices, faces + len(solid[0]), voxel)))

    @contextlib.contextmanager
    def away(self):
        """Wait in the RAM meanwhile, to leave the video memory to others."""
        def move(device):
            for grid in (self.grid, self.points):
                grid.places, grid.keys = grid.places.to(device), grid.keys.to(device)
                grid.order = None if grid.order is None else grid.order.to(device)
            self.values, self.cut, self.open = (part.to(device) for part in (self.values, self.cut, self.open))
            self.glass = self.glass and tuple(part.to(device) for part in self.glass)

        home = self.open.device
        move("cpu")
        torch.cuda.empty_cache()
        yield
        torch.cuda.empty_cache()                                                       # what the others left behind
        move(home)

    def _between(self, low, high):
        """The numbers of the corners in these layers of the grid. The corners are sorted by x."""
        corners = self.points.places
        ends = torch.tensor([low, high], dtype=corners.dtype, device=corners.device)
        return slice(*torch.searchsorted(corners[:, 0].contiguous(), ends).tolist())

    def _layers(self, low, high, edge=0):
        """
        These layers of the grid, with `edge` more cells on every side, as a solid. Returns the numbers of the corners
        in it, their cells, the place of the first cell, which cells are known and which are inside of the model.
        """
        near = self._between(low - edge, high + edge)
        here = self.points.places[near].long()
        if not len(here):
            return None
        torch.cuda.empty_cache()                       # all layers have other sizes, so memory is hardly used again
        start = (here.amin(0) - edge).clamp(min=0)
        start[0] = max(low - edge, 0)
        end = (here.amax(0) + edge + 1).clamp(max=self.grid.size + 1)
        cells = tuple((here - start).unbind(1))
        known, solid = torch.zeros(2, *(end - start).tolist(), dtype=torch.bool, device=here.device)
        known[cells], solid[cells] = True, ~self.open[near]
        return near, cells, start, known, _guess(solid, known)

    def body(self, block):
        """The share of every block of `block` cells that is inside of the model, as a cube."""
        count, thick = self.grid.size // block + 1, 8 * block
        result = torch.zeros(count, count, count, device=self.open.device)
        for low in range(0, self.grid.size + 1, thick):
            layers = self._layers(low, low + thick)
            if layers:
                _, _, start, _, solid = layers
                room = []
                for first, cells in zip(reversed(start.tolist()), reversed(solid.shape)):      # up to whole blocks
                    room += [first % block, -(first + cells) % block]
                share = F.avg_pool3d(F.pad(solid.float()[None, None], room), block)[0, 0]
                x, y, z = (start // block).tolist()
                result[x:x + share.shape[0], y:y + share.shape[1], z:z + share.shape[2]] += share
        return result

    def _hidden(self, where, block, width):
        """
        What cannot be seen from at least two directions if all holes in the fur up to this width are closed. Returns a
        cube with one cell for every two corners along each axis. where: which blocks of `block` voxels are fur.
        """
        device, blocks, cell = where.device, where.nonzero(), torch.arange(block // 2, device=where.device)
        cells = (blocks[:, None] * len(cell) + torch.cartesian_prod(cell, cell, cell)).reshape(-1, 3)
        solid = self.points.places[~self.open]
        fur = where[(solid // block).long().unbind(1)]
        first, last = blocks.amin(0), blocks.amax(0) + 1
        middle = (first + last) * block / 2
        pixels = int((last - first).float().norm()) * block // 2 + 2 * width                # of two voxels each
        below, seen = -4.0 * self.grid.size, torch.zeros(len(cells), dtype=torch.int16, device=device)

        def look(places, view):
            x, y, away = ((places - middle) @ view).unbind(1)
            x, y = ((place + pixels / 2).long().clamp(0, pixels - 1) for place in (x, y))
            return y * pixels + x, -away

        for view in _views(BEAMS, 2):
            view, land = view.to(device), torch.full((2, pixels * pixels), below, device=device)
            for some, there in zip(solid.split(PART), fur.split(PART)):
                pixel, height = look(some, view)
                land[0].scatter_reduce_(0, pixel, height, "amax")                      # everything
                land[1].scatter_reduce_(0, pixel[there], height[there], "amax")        # the fur alone
            top = _flood(land[1].view(1, pixels, pixels), width // 2 + 1).flatten().maximum(land[0])
            for some, sum_ in zip(cells.split(PART), seen.split(PART)):
                pixel, height = look(some * 2 + 0.5, view)
                sum_ += height > top[pixel] + 1
        hidden = torch.zeros((len(where) * len(cell),) * 3, dtype=torch.bool, device=device)
        hidden[cells[seen < 2].unbind(1)] = True
        return hidden

    def fill(self, where, block, width, steps, thick=32):
        """
        Make fur solid: close holes that are not wider than `width` voxels, and then all gaps that a ball with a radius
        of `steps` voxels does not fit into. where: a cube that says for blocks of `block` voxels which are fur. Works
        on `thick` layers of the grid at a time.
        """
        hidden = self._hidden(where, block, width)
        found, opened, lights = [], [], []
        for low in range(0, self.grid.size + 1, thick):
            if not where[low // block:(low + thick - 1) // block + 1].any():           # these corners stay
                own = self._between(low, low + thick)
                found.append(self.points.places[own])
                opened.append(self.open[own])
                lights.append(self.glass[1][own] if self.glass else None)
                continue
            layers = self._layers(low, low + thick, 2 * steps + 2)
            if not layers:
                continue
            near, cells, start, known, solid = layers
            lit = ~solid
            if self.glass:
                lit[cells] = self.glass[1][near]
            x, y, z = (torch.arange(first, first + n, device=solid.device)
                       for first, n in zip(start.tolist(), solid.shape))
            x, y = x[:, None, None], y[:, None]
            new = _close(solid | hidden[x // 2, y // 2, z // 2], steps) & where[x // block, y // block, z // block]
            new &= ~solid
            solid |= new
            known |= _grow(new, True)
            # Only corners next to a surface are needed
            wanted = _grow(solid & known, True) & _grow(~solid & known, True)
            lit &= ~new
            if self.glass:
                wanted |= _grow(lit & known, True) & _grow(~lit & known, True)
            wanted &= known
            own = low - int(start[0])
            wanted[:own], wanted[own + thick:] = False, False
            found.append((wanted.nonzero() + start).to(self.points.places.dtype))
            opened.append(~solid[wanted])
            lights.append(lit[wanted])
        self.points = Grid(torch.cat(found), self.grid.size + 1, sorted_=True)
        self.open = torch.cat(opened)
        if self.glass:
            self.glass = self.glass[0], torch.cat(lights)
