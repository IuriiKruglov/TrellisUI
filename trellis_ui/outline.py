"""
Trellis UI - how well does a rough shape fit the photos, and which part of it do they show?

TRELLIS never compares its shape with the photos. Here the voxels of the rough shape are projected from many
directions. The camera whose outline fits the outline of a photo best is searched, and the overlap of the two is the
score: 1 means identical, a correct model reaches 0.8 to 0.9, because voxels are coarse.

The same camera tells what a photo cannot show. That is where a text hint has the say.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import numpy as np
import torch
import torch.nn.functional as F

SIZE = 96                                             # outlines are compared as pictures of 96 x 96 pixels
MARGIN = 1.2                                          # empty space around the object, the same as in TRELLIS' own crop
DEPTH = 4                                             # voxels behind the visible surface, there the hidden part begins


def of_photo(opaque):
    """The outline of a photo: opaque pixels (True / False), cropped to the object and scaled down."""
    rows, columns = np.nonzero(opaque)
    centre = (rows.max() + rows.min()) / 2, (columns.max() + columns.min()) / 2
    side = (max(np.ptp(rows), np.ptp(columns)) + 1) * MARGIN
    grid = ((np.arange(SIZE * 3) + 0.5) / (SIZE * 3) - 0.5) * side
    y, x = (np.round(c + grid).astype(int) for c in centre)
    inside = ((y >= 0) & (y < opaque.shape[0]))[:, None] & ((x >= 0) & (x < opaque.shape[1]))[None]
    fine = opaque[y.clip(0, opaque.shape[0] - 1)][:, x.clip(0, opaque.shape[1] - 1)] & inside
    return torch.from_numpy(fine.reshape(SIZE, 3, SIZE, 3).mean((1, 3)) > 0.5)


def project(points, yaw, pitch, near):
    """
    How cameras see the points: how far to the right, how far up and how far towards the camera. Angles in degrees,
    yaw 0 looks from +Y as in TRELLIS. near is 1 / distance of the camera, measured in sizes of the object: 0 means no
    perspective.
    """
    yaw, pitch, near = (torch.as_tensor(a, dtype=torch.float32, device=points.device).view(-1, 1)
                        for a in (np.radians(yaw), np.radians(pitch), near))
    x, y, z = points.unbind(1)
    front = torch.sin(yaw) * x + torch.cos(yaw) * y
    height = front * torch.cos(pitch) + z * torch.sin(pitch)
    scale = 1 / (1 - near * height)
    right = (torch.sin(yaw) * y - torch.cos(yaw) * x) * scale
    return right, (z * torch.cos(pitch) - front * torch.sin(pitch)) * scale, height


def of_voxels(points, yaw, pitch, near):
    """Outlines of the shape from several cameras at once."""
    right, up, _ = project(points, yaw, pitch, near)
    low = torch.stack([right.amin(1), up.amin(1)], 1)
    high = torch.stack([right.amax(1), up.amax(1)], 1)
    centre, side = (low + high) / 2, ((high - low).amax(1, keepdim=True) + 1 / 64) * MARGIN
    column = ((right - centre[:, :1]) / side + 0.5) * SIZE
    row = (0.5 - (up - centre[:, 1:]) / side) * SIZE
    picture = torch.zeros(len(right), SIZE * SIZE, device=points.device)
    number = torch.arange(len(right), device=points.device).view(-1, 1)
    for a in (-0.6, 0.6):                             # a voxel covers a little more than one pixel
        for b in (-0.6, 0.6):
            picture[number, (row + a).long().clamp(0, SIZE - 1) * SIZE + (column + b).long().clamp(0, SIZE - 1)] = 1
    picture = F.max_pool2d(picture.view(-1, 1, SIZE, SIZE), 3, 1, 1)                 # close the gaps between voxels
    return -F.max_pool2d(-picture, 3, 1, 1)[:, 0] > 0.5


def camera(voxels, photo, unlikely=None):
    """
    The camera whose outline of the shape overlaps the photo's outline best: overlap (0 to 1), yaw, pitch, near. From
    behind, many things have the same outline as from the front. Then the camera farther away from the yaw `unlikely`
    wins, if it is given.
    """
    points, photo = (voxels.float() + 0.5) / 64 - 0.5, photo.to(voxels.device)
    best = -1.0, 0.0, 0.0, 0.0, 0.0
    cameras = np.arange(0, 360, 10), np.arange(-20, 61, 10), np.array([0.05, 0.4])
    for step in (5, 2, None):
        for part in np.array_split(np.stack(np.meshgrid(*cameras, indexing="ij"), -1).reshape(-1, 3), 8):
            shape = of_voxels(points, *part.T)
            overlap = ((shape & photo).sum((1, 2)) / (shape | photo).sum((1, 2))).cpu().numpy()
            score = overlap if unlikely is None else overlap - 0.02 * np.cos(np.radians(part[:, 0] - unlikely))
            i = int(score.argmax())
            best = max(best, (float(score[i]), float(overlap[i]), *part[i]))
        if step:                                      # look closer around the best camera so far
            around = np.arange(-2, 3) * step
            cameras = best[2] + around, best[3] + around, np.clip(best[4] + around / 50, 0, 0.7)
    return best[1:]


class View:
    """
    What a photo shows of a shape that is still growing, and what it cannot show. look() is called again and again, and
    the view that fits the photo best is kept. So it gets more exact with time, but a thing that a text adds beside the
    object does not disturb it.
    """

    def __init__(self, photo):
        self.photo, self.overlap, self.yaw = photo, 0.0, None
        self.hidden = None                            # which cells of the cube lie behind the visible surface

    def look(self, solid, unlikely):
        """solid: a cube of 64 x 64 x 64 cells. unlikely: see camera()."""
        overlap, yaw, pitch, near = camera(solid.nonzero(), self.photo, unlikely) if solid.any() else (0.0,) * 4
        if overlap <= self.overlap:
            if self.hidden is None:
                self.hidden = torch.zeros_like(solid)
            return
        self.overlap, self.yaw = overlap, yaw
        yaw, pitch = np.radians(yaw), np.radians(pitch)
        ahead = torch.tensor([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)],
                             dtype=torch.float32, device=solid.device)
        cells = torch.cartesian_prod(*[torch.arange(64, device=solid.device)] * 3) + 0.5
        way = F.normalize(ahead * 64 / max(near, 0.01) + 32 - cells, dim=1)                   # towards the camera
        blocked, beyond = torch.zeros(2, len(cells), dtype=torch.bool, device=solid.device)
        for step in range(112):                       # the diagonal of the cube
            for found, sign in ((blocked, 1), (beyond, -1)):
                places = (cells + sign * step * way).floor().long()
                inside = ((places >= 0) & (places < 64)).all(1)
                if sign < 0 or step >= DEPTH:
                    found |= inside & solid[places.clamp(0, 63).unbind(1)]
        # In front of the object the photo shows that nothing is there. Beside it, a text may add things in the rear.
        height = cells @ ahead
        rear = height < height[solid.flatten()].mean()
        self.hidden = (blocked | ~beyond & rear).view(64, 64, 64)
