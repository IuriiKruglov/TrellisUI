"""
Trellis UI - work on finished meshes: close, reduce, unwrap, carry colours over. NumPy and SciPy, no GPU.
vertices are n x 3 numbers, faces n x 3 indices.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ASIDE = 2                               # glass stands so far beside the rest while we work, so that nothing mixes
HOLLOW = 1e-3                           # mean depth from which a surface that looks inwards is a hollow, not a sheet


def connect(a, b, count):
    """Labels of the connected parts of `count` things, of which a[i] and b[i] touch."""
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (count, count)), directed=False)


def _edges(faces, count):
    """The three edges of every face: a number that does not depend on the direction, start and end."""
    start, end = faces.T.ravel().astype(np.int64), np.roll(faces, -1, 1).T.ravel().astype(np.int64)
    return np.minimum(start, end) * count + np.maximum(start, end), start, end


def put_back(vertices, faces):
    """Move the glass to its place. Returns the vertices, and for every face whether it is glass."""
    aside = vertices[:, 0] > ASIDE / 2
    return vertices - np.outer(aside, (ASIDE, 0, 0)).astype(vertices.dtype), aside[faces[:, 0]]


def corners_and_normals(vertices, faces):
    """The corners of all faces and their normals, twice as long as the faces are large."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return a, b, c, np.cross(b - a, c - a)


def smooth_normals(vertices, faces):
    """A direction of length 1 for every vertex, large faces count more. Zero where a vertex belongs to no face."""
    *_, normals = corners_and_normals(vertices, faces)
    normals = np.stack([np.bincount(faces.T.ravel(), np.tile(column, 3), len(vertices)) for column in normals.T], 1)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)


def corner_normals(vertices, faces, angle):
    """
    The same for every corner of every face (faces x 3 x 3), but edges sharper than `angle` degrees stay sharp: only
    faces that are connected around the corner by softer edges are averaged. That is what "Shade Smooth by Angle" does.
    """
    count = len(faces)
    keys, _, _ = _edges(faces, len(vertices))                                    # edge i of all faces, then edge i + 1
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    first = np.r_[True, keys[1:] != keys[:-1]]
    pair = np.flatnonzero(first & np.r_[~first[1:], False] & np.r_[first[2:], True, True])     # edges with two faces
    one, two = order[pair], order[pair + 1]
    *_, normals = corners_and_normals(vertices, faces)
    unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    soft = (unit[one % count] * unit[two % count]).sum(1) > np.cos(np.radians(angle))
    one, two = one[soft], two[soft]
    # Edge e runs from corner e to corner `after`, and the face on the other side runs through it the other way round
    after_one, after_two = (one + count) % (3 * count), (two + count) % (3 * count)
    vertex = faces.T.ravel()
    turned = vertex[one] == vertex[after_two]
    groups, group = connect(np.r_[one, after_one], np.r_[np.where(turned, after_two, two),
                                                         np.where(turned, two, after_two)], 3 * count)
    sums = np.stack([np.bincount(group, np.tile(column, 3), groups) for column in normals.T], 1)
    sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-30)
    return sums[group].reshape(3, count, 3).transpose(1, 0, 2)


def _rim(faces, count):
    """Start and end of all edges that have a face on one side only."""
    keys, start, end = _edges(faces, count)
    _, where, times = np.unique(keys, return_index=True, return_counts=True)
    where = where[times == 1]
    return start[where], end[where]


def close(vertices, faces, hair=None, smallest=1e-5):
    """
    Remove loose parts with an area below `smallest`, for a model of size 1, and close all holes. Only glass stays open
    where it ends. hair: for every vertex the area up to which a loose part is a stray hair and goes as well, 0 where
    there is no fur. Hollows inside of fur go too. Returns the vertices, the new ones last, and the faces.
    """
    count = len(vertices)
    first, *_, normals = corners_and_normals(vertices, faces)
    parts, part = connect(np.r_[faces[:, 0], faces[:, 1]], np.r_[faces[:, 1], faces[:, 2]], count)
    own = part[faces[:, 0]]
    area = np.bincount(own, np.linalg.norm(normals, axis=1) / 2, parts)
    if hair is not None:
        def mean(values):
            return np.bincount(own, values, parts) / np.maximum(np.bincount(own, minlength=parts), 1)

        middle = np.stack([mean(first[:, axis]) for axis in range(3)], 1).astype(first.dtype)
        volume = np.bincount(own, np.einsum("nc,nc->n", first - middle[own], normals), parts) / 6
        limit = mean(hair[faces[:, 0]])
        area[(mean(hair[faces[:, 0]] > 0) > 0.5) & ((2 * volume < -HOLLOW * area) | (area < limit))] = 0
    faces = faces[area[own] >= smallest]

    start, end = _rim(faces[vertices[faces[:, 0], 0] < ASIDE / 2], count)
    leaving, arriving = np.bincount(start, minlength=count), np.bincount(end, minlength=count)
    holes, hole = connect(start, end, count)
    simple = np.ones(holes, bool)                                                # a single loop, touched nowhere twice
    simple[hole[(leaving > 1) | (arriving > 1) | (leaving != arriving)]] = False
    good = simple[hole[start]]
    start, end = start[good], end[good]
    names, number = np.unique(hole[start], return_inverse=True)
    share = np.bincount(number)
    middle = np.stack([np.bincount(number, vertices[start, axis]) / share for axis in range(3)], 1) if len(names) else \
        np.zeros((0, 3))
    vertices = np.concatenate([vertices, middle.astype(vertices.dtype)])
    faces = np.concatenate([faces, np.stack([end, start, count + number], 1).astype(faces.dtype)])
    return vertices, faces


def fill(values, known, faces):
    """Values for vertices that have none: the mean of their neighbours, step by step from the known ones."""
    _, start, end = _edges(faces, len(values))
    values, known = values.copy(), known.copy()
    while True:
        way = known[start] & ~known[end]
        share = np.bincount(end[way], minlength=len(values))
        found = share > 0
        if not found.any():
            return values
        for column in values.T:
            column[found] = np.bincount(end[way], column[start[way]], len(values))[found] / share[found]
        known |= found


def reduce(vertices, faces, target, force=3):
    """
    Fewer triangles with as little change of the shape as possible. Nothing would keep the outline of a pane of glass,
    since moving it along the pane costs nothing. So walls stand on it meanwhile.
    With thousands of small things the target is out of reach at first, then this is repeated with more `force`.
    """
    import fast_simplification
    if len(faces) <= target:
        return vertices, faces
    count = len(vertices)
    start, end = _rim(faces[vertices[faces[:, 0], 0] > ASIDE / 2], count)
    if len(start):
        foot, top = np.unique(np.r_[start, end], return_inverse=True)
        left, right = count + top.reshape(2, -1)
        height = 8 * np.linalg.norm(vertices[end] - vertices[start], axis=1).mean()
        vertices = np.concatenate([vertices, vertices[foot] + height * smooth_normals(vertices, faces)[foot]])
        faces = np.concatenate([faces, np.stack([end, start, left], 1), np.stack([end, left, right], 1)])
    total = len(vertices)
    vertices, faces, joined = fast_simplification.simplify(vertices.astype(np.float32), faces.astype(np.int32),
                                                           target_count=target, agg=force, return_collapses=True)
    if len(start):
        # The tops of the walls are still the last vertices, since open edges are only joined with each other
        into = np.arange(total)
        into[joined[:, 1]] = joined[:, 0]
        while (into != into[into]).any():
            into = into[into]
        start, end, left, right = (into[some] for some in (start, end, left, right))
        tops = np.unique(np.r_[left[start != end], left[left != right], right[left != right]])
        faces = faces[(faces < len(vertices) - len(tops)).all(1)]
    # Two triangles back to back enclose nothing
    _, which, times = np.unique(np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True)
    used, faces = np.unique(faces[times[which.ravel()] == 1], return_inverse=True)
    vertices, faces = vertices[used], faces.reshape(-1, 3)
    return reduce(vertices, faces, target, force + 2) if force < 9 else (vertices, faces)


def texels(uvs, corners, size, most=1 << 24):
    """
    Which triangle covers which pixel of a texture, row 0 at the bottom, or -1, and the weights of its three corners
    for the covered pixels. Every triangle is tried on all pixels of the rectangle around it.
    """
    places = uvs[corners].astype(np.float32) * size - 0.5                       # pixel k has its middle at k
    low = np.ceil(places.min(1)).clip(0, size - 1).astype(np.int64)
    shape = np.floor(places.max(1)).clip(-1, size - 1).astype(np.int64) - low + 1
    count = shape.clip(0).prod(1)
    result, total = np.full(size * size, -1, np.int32), count.cumsum()

    def weights(triangle, x, y):
        a, b, c = (places[triangle, i] for i in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        area = np.where(np.abs(area) < 1e-12, np.inf, area)
        second = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / area
        third = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / area
        return np.stack([1 - second - third, second, third], 1), np.isfinite(area)

    first = 0
    while first < len(count):                                                   # as many triangles as fit into memory
        last = max(np.searchsorted(total, (total[first - 1] if first else 0) + most, "right"), first + 1)
        triangle = np.repeat(np.arange(first, last), count[first:last])
        number = np.arange(len(triangle)) - np.repeat(total[first:last] - count[first:last], count[first:last]) + (
            total[first - 1] if first else 0)
        x = low[triangle, 0] + number % shape[triangle, 0]
        y = low[triangle, 1] + number // shape[triangle, 0]
        share, fine = weights(triangle, x, y)
        fine &= (share >= -1e-5).all(1)
        result[y[fine] * size + x[fine]] = triangle[fine]
        first = last
    covered = np.flatnonzero(result >= 0)
    share, _ = weights(result[covered], covered % size, covered // size)
    return result.reshape(size, size), share


def transfer(places, normals, vertices, faces, values, voxel, near=8, far=100):
    """
    The values of a raw mesh at places on its reduced version. `values` belong to the raw vertices, which are about one
    `voxel` apart. Every place gets the mean of the vertices around it, close ones count more. Those that look to the
    other side are left out, otherwise the back of a thin wall would shine through.
    """
    from scipy.spatial import cKDTree
    used = np.unique(faces)
    directions, values = smooth_normals(vertices, faces)[used].astype(np.float32), values[used]
    tree = cKDTree(vertices[used], balanced_tree=False)
    result = np.zeros((len(places), values.shape[1]), np.float32)
    for left in np.array_split(np.arange(len(places)), len(places) // 500_000 + 1):
        for count in (near, far):
            if not len(left):
                break
            distance, index = tree.query(places[left], min(count, len(used)), workers=-1)
            facing = np.einsum("nki,ni->nk", directions[index], normals[left]) > 0
            found = facing.any(1)
            if count == far:                                                    # nothing better around: the nearest
                facing[~found, 0], found = True, np.ones(len(left), bool)
            distance = np.where(facing, distance, np.inf)[found]
            weight = np.exp(2 * (distance.min(1, keepdims=True) ** 2 - distance ** 2) / voxel ** 2)
            result[left[found]] = np.einsum("nk,nkc->nc", weight, values[index[found]]) / weight.sum(1, keepdims=True)
            left = left[~found]
    return result


def unwrap(vertices, faces, limit=60_000, piece=10_000):
    """
    Returns, for a mesh that is split along the seams, the old vertex and the place in the texture of every new vertex,
    and the faces. xatlas gets slow with large meshes and uses one thread per mesh. So a dense model is cut into pieces
    that share one texture: that is 4 to 6 times faster on two cores alone, with as many seams as before.
    """
    import xatlas
    centres, pieces, todo = vertices[faces].mean(1), [], [np.arange(len(faces))]
    while todo:
        part = todo.pop()
        if len(part) <= (piece if len(faces) > limit else limit):
            pieces.append(part)
            continue
        places, half = centres[part], len(part) // 2                             # cut in the middle of the longest side
        order = np.argpartition(places[:, np.ptp(places, axis=0).argmax()], half)
        todo += [part[order[:half]], part[order[half:]]]
    atlas, used = xatlas.Atlas(), []
    for part in pieces:
        points, corners = np.unique(faces[part], return_inverse=True)
        atlas.add_mesh(vertices[points], corners.reshape(-1, 3).astype(np.uint32))
        used.append(points)
    atlas.generate()
    source, corners, uvs, count = [], np.zeros((len(faces), 3), np.int64), [], 0
    for i, part in enumerate(pieces):
        points, triangles, places = atlas[i]
        source.append(used[i][points])
        corners[part] = triangles.astype(np.int64) + count
        uvs.append(places)
        count += len(points)
    return np.concatenate(source), corners, np.concatenate(uvs)
