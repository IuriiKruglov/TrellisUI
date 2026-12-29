# -----------------------------------------------------------------------------
# cube2mesh.py - sparse, low-VRAM mesh extraction for TRELLIS (v1)
#
# Authors: Iurii Kruglov, Claude (Anthropic)
# Based on trellis/representations/mesh/cube2mesh.py from microsoft/TRELLIS (MIT)
#
# Install: replace the file of the same name (keep a backup). It is the same file
# in microsoft/TRELLIS and in IgorAherne/trellis-stable-projectorz, so this
# replacement fits both.
#
# Why: the stock version works on a dense 256^3 grid although only about 7 % of
# its cells hold data, and its grid tables (1.4 GiB) stay on the GPU all the time,
# even while the decoder itself is offloaded to the CPU.
#
# What changes:
#   * FlexiCubes receives only the cubes the surface passes through;
#   * no grid tables are kept on the GPU between calls;
#   * extraction always runs in float32, also when the networks run in float16,
#     so vertices are no longer rounded to the coarse float16 step.
#
# Live tensors at 17.5 k active voxels (traced on a CPU, --precision half):
#   mesh extraction     3.77 -> 0.71 GiB
#   whole mesh decoder  4.39 -> 1.91 GiB   (--precision full: 2.71 GiB)
# In float32 the mesh is the same as the stock one, bit for bit.
# Not yet tried on a GPU with the real weights.
#
# Training still uses the original dense path.
# -----------------------------------------------------------------------------
import torch
from ...modules.sparse import SparseTensor
from easydict import EasyDict as edict
from .utils_cube import *
from .flexicubes.flexicubes import FlexiCubes


def _linear(xyz, n):
    """(..., 3) integer grid coordinates -> index in a flattened n^3 grid."""
    xyz = xyz.long()
    return (xyz[..., 0] * n + xyz[..., 1]) * n + xyz[..., 2]


def _unlinear(idx, n):
    """Inverse of _linear()."""
    return torch.stack([idx // (n * n), (idx // n) % n, idx % n], dim=-1)


def _mark(idx, size):
    """Sorted unique values of idx. A bool mask is far cheaper than torch.unique()."""
    mask = torch.zeros(size, dtype=torch.bool, device=idx.device)
    mask[idx.reshape(-1)] = True
    return torch.nonzero(mask).squeeze(1)


class SurfaceFlexiCubes(FlexiCubes):
    """
    FlexiCubes that is fed with surface cubes only.

    The stock _get_case_id() assumes that cube_idx covers the whole grid and builds
    a dense res^3 x 5 table to look at one neighbour of every ambiguous cube. Here
    the neighbour is found from the cubes' own coordinates (set in cube_xyz).
    """
    cube_xyz = None

    @torch.no_grad()
    def _get_case_id(self, occ_fx8, surf_cubes, res):
        table = self.check_table
        bits = self.cube_corners_idx.to(device=table.device, dtype=table.dtype)
        case_ids = (occ_fx8[surf_cubes].to(table.dtype) * bits).sum(-1, dtype=table.dtype)

        config = table[case_ids]
        ambiguous = torch.nonzero(config[:, 0] == 1).squeeze(1)
        if ambiguous.numel() == 0:
            return case_ids
        config = config[ambiguous]
        xyz = self.cube_xyz[surf_cubes][ambiguous]

        is_ambiguous = torch.zeros(res ** 3, dtype=torch.bool, device=table.device)
        is_ambiguous[_linear(xyz, res)] = True

        # If two cubes with cases C16 and C19 share an ambiguous face, both are inverted.
        neighbour = xyz + config[:, 1:4]
        inside = ((neighbour >= 0) & (neighbour < res)).all(-1)
        invert = torch.zeros_like(inside)
        invert[inside] = is_ambiguous[_linear(neighbour[inside], res)]
        case_ids[ambiguous[invert]] = config[invert, -1]
        return case_ids


class MeshExtractResult:
    def __init__(self,
        vertices,
        faces,
        vertex_attrs=None,
        res=64
    ):
        self.vertices = vertices
        self.faces = faces.long()
        self.vertex_attrs = vertex_attrs
        self.face_normal = self.comput_face_normals(vertices, faces)
        self.res = res
        self.success = (vertices.shape[0] != 0 and faces.shape[0] != 0)

        # training only
        self.tsdf_v = None
        self.tsdf_s = None
        self.reg_loss = None
        
    def comput_face_normals(self, verts, faces):
        i0 = faces[..., 0].long()
        i1 = faces[..., 1].long()
        i2 = faces[..., 2].long()

        v0 = verts[i0, :]
        v1 = verts[i1, :]
        v2 = verts[i2, :]
        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        face_normals = torch.nn.functional.normalize(face_normals, dim=1)
        # print(face_normals.min(), face_normals.max(), face_normals.shape)
        return face_normals[:, None, :].repeat(1, 3, 1)
                
    def comput_v_normals(self, verts, faces):
        i0 = faces[..., 0].long()
        i1 = faces[..., 1].long()
        i2 = faces[..., 2].long()

        v0 = verts[i0, :]
        v1 = verts[i1, :]
        v2 = verts[i2, :]
        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        v_normals = torch.zeros_like(verts)
        v_normals.scatter_add_(0, i0[..., None].repeat(1, 3), face_normals)
        v_normals.scatter_add_(0, i1[..., None].repeat(1, 3), face_normals)
        v_normals.scatter_add_(0, i2[..., None].repeat(1, 3), face_normals)

        v_normals = torch.nn.functional.normalize(v_normals, dim=1)
        return v_normals   


class SparseFeatures2Mesh:
    def __init__(self, device="cuda", res=64, use_color=True):
        '''
        a model to generate a mesh from sparse features structures using flexicube
        '''
        super().__init__()
        self.device=device
        self.res = res
        self.mesh_extractor = SurfaceFlexiCubes(device=device)
        self.sdf_bias = -1.0 / res
        self.use_color = use_color
        self._dense = None      # (FlexiCubes, reg_c, reg_v), built on the first training step
        self._calc_layout()
    
    def _calc_layout(self):
        LAYOUTS = {
            'sdf': {'shape': (8, 1), 'size': 8},
            'deform': {'shape': (8, 3), 'size': 8 * 3},
            'weights': {'shape': (21,), 'size': 21}
        }
        if self.use_color:
            '''
            6 channel color including normal map
            '''
            LAYOUTS['color'] = {'shape': (8, 6,), 'size': 8 * 6}
        self.layouts = edict(LAYOUTS)
        start = 0
        for k, v in self.layouts.items():
            v['range'] = (start, start + v['size'])
            start += v['size']
        self.feats_channels = start
        
    def get_layout(self, feats : torch.Tensor, name : str):
        if name not in self.layouts:
            return None
        return feats[:, self.layouts[name]['range'][0]:self.layouts[name]['range'][1]].reshape(-1, *self.layouts[name]['shape'])
    
    def __call__(self, cubefeats : SparseTensor, training=False):
        """
        Generates a mesh based on the specified sparse voxel structures.
        Args:
            cube_attrs [Nx21] : Sparse Tensor attrs about cube weights
            verts_attrs [Nx10] : [0:1] SDF [1:4] deform [4:7] color [7:10] normal 
        Returns:
            return the success tag and ni you loss, 
        """
        if training:
            return self._extract_dense(cubefeats)
        return self._extract_sparse(cubefeats)

    @torch.no_grad()
    def _extract_sparse(self, cubefeats : SparseTensor):
        coords = cubefeats.coords[:, 1:]
        feats = cubefeats.feats
        device = feats.device
        res, R = self.res, self.res + 1
        corners = cube_corners.to(device)
        corner_step = _linear(corners, R)       # linear offset of each of the 8 corners

        sdf, deform, color, weights = [self.get_layout(feats, name) for name in ['sdf', 'deform', 'color', 'weights']]

        # 1. Grid vertices touched by active cubes, in the order torch.unique(dim=0) gives.
        corner_ids = _linear(coords, R)[:, None] + corner_step
        vert_ids = _mark(corner_ids, R ** 3)
        num_verts = vert_ids.shape[0]
        slot = torch.full((R ** 3,), -1, dtype=torch.int32, device=device)
        slot[vert_ids] = torch.arange(num_verts, dtype=torch.int32, device=device)
        cubes = slot[corner_ids].long()
        del corner_ids

        # 2. Average the corner values of neighbouring cubes on the shared vertices.
        v_sdf = cubes_to_verts(num_verts, cubes, sdf.float() + self.sdf_bias)[:, 0]
        v_deform = cubes_to_verts(num_verts, cubes, deform.float())
        v_color = cubes_to_verts(num_verts, cubes, color.float()) if self.use_color else None
        del cubes, sdf, deform, color

        # 3. Cubes crossed by the surface. Every one of them has a corner with sdf < 0, and
        #    such corners exist only among the active vertices (the rest of the grid is +1).
        inside = v_sdf < 0
        inside_xyz = _unlinear(vert_ids[inside], R)
        candidates = torch.zeros(res ** 3, dtype=torch.bool, device=device)
        for corner in corners:
            c = inside_xyz - corner
            c = c[((c >= 0) & (c < res)).all(-1)]
            candidates[_linear(c, res)] = True
        cube_xyz = _unlinear(torch.nonzero(candidates).squeeze(1), res)
        del candidates, inside_xyz

        cube_corner_ids = _linear(cube_xyz, R)[:, None] + corner_step
        s = slot[cube_corner_ids]
        count = ((s >= 0) & inside[s.clamp(min=0).long()]).sum(-1)
        crossed = (count > 0) & (count < 8)
        cube_xyz, cube_corner_ids = cube_xyz[crossed], cube_corner_ids[crossed]
        del s, count, crossed, inside

        # 4. Compact vertex list of these cubes. Vertices without data get the values the
        #    dense grid has there: sdf = 1, deform = 0, color = 0.
        used = _mark(cube_corner_ids, R ** 3)
        src = slot[used].long()
        known = src >= 0
        src = src[known]

        def gather(values, fill):
            out = torch.full((used.shape[0], *values.shape[1:]), fill, dtype=torch.float32, device=device)
            out[known] = values[src]
            return out

        s_sdf = gather(v_sdf, 1.0)
        s_deform = gather(v_deform, 0.0)
        s_color = gather(v_color, 0.0) if self.use_color else None
        slot[used] = torch.arange(used.shape[0], dtype=torch.int32, device=device)
        cube_idx = slot[cube_corner_ids].long()
        positions = get_defomed_verts(_unlinear(used, R), s_deform, res)
        del slot, used, src, known, cube_corner_ids, v_sdf, v_deform, v_color, s_deform

        # 5. FlexiCubes weights of these cubes (0 where the cube itself is not active).
        cube_slot = torch.full((res ** 3,), -1, dtype=torch.int32, device=device)
        cube_slot[_linear(coords, res)] = torch.arange(coords.shape[0], dtype=torch.int32, device=device)
        src = cube_slot[_linear(cube_xyz, res)].long()
        known = src >= 0
        s_weights = torch.zeros((cube_xyz.shape[0], weights.shape[1]), dtype=torch.float32, device=device)
        s_weights[known] = weights[src[known]].float()
        del cube_slot, src, known

        self.mesh_extractor.cube_xyz = cube_xyz
        vertices, faces, _, colors = self.mesh_extractor(
            voxelgrid_vertices=positions,
            scalar_field=s_sdf,
            cube_idx=cube_idx,
            resolution=res,
            beta=s_weights[:, :12],
            alpha=s_weights[:, 12:20],
            gamma_f=s_weights[:, 20],
            voxelgrid_colors=s_color,
            training=False)
        self.mesh_extractor.cube_xyz = None

        return MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=res)

    def _extract_dense(self, cubefeats : SparseTensor):
        """The original implementation, kept for training."""
        if self._dense is None:
            verts, cube = construct_dense_grid(self.res, self.device)
            self._dense = (FlexiCubes(device=self.device), cube.to(self.device), verts.to(self.device))
        flexicubes, reg_c, reg_v = self._dense

        # add sdf bias to verts_attrs
        coords = cubefeats.coords[:, 1:]
        feats = cubefeats.feats
        
        sdf, deform, color, weights = [self.get_layout(feats, name) for name in ['sdf', 'deform', 'color', 'weights']]
        sdf += self.sdf_bias
        v_attrs = [sdf, deform, color] if self.use_color else [sdf, deform]
        v_pos, v_attrs, reg_loss = sparse_cube2verts(coords, torch.cat(v_attrs, dim=-1), training=True)
        v_attrs_d = get_dense_attrs(v_pos, v_attrs, res=self.res+1, sdf_init=True)
        weights_d = get_dense_attrs(coords, weights, res=self.res, sdf_init=False)
        if self.use_color:
            sdf_d, deform_d, colors_d = v_attrs_d[..., 0], v_attrs_d[..., 1:4], v_attrs_d[..., 4:]
        else:
            sdf_d, deform_d = v_attrs_d[..., 0], v_attrs_d[..., 1:4]
            colors_d = None
            
        x_nx3 = get_defomed_verts(reg_v, deform_d, self.res)
        
        vertices, faces, L_dev, colors = flexicubes(
            voxelgrid_vertices=x_nx3,
            scalar_field=sdf_d,
            cube_idx=reg_c,
            resolution=self.res,
            beta=weights_d[:, :12],
            alpha=weights_d[:, 12:20],
            gamma_f=weights_d[:, 20],
            voxelgrid_colors=colors_d,
            training=True)
        
        mesh = MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=self.res)
        if mesh.success:
            reg_loss += L_dev.mean() * 0.5
        reg_loss += (weights[:,:20]).abs().mean() * 0.2
        mesh.reg_loss = reg_loss
        mesh.tsdf_v = get_defomed_verts(v_pos, v_attrs[:, 1:4], self.res)
        mesh.tsdf_s = v_attrs[:, 0]
        return mesh
