import sys
import os
import traceback
import torch
import math
import numpy as np
import torch.nn.functional as F
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
custom_nodes_dir = os.path.dirname(current_dir)

trellis_imported = False
import_error_details = ""

for folder in os.listdir(custom_nodes_dir):
    potential_path = os.path.join(custom_nodes_dir, folder)
    if not os.path.isdir(potential_path): continue

    target_v2 = os.path.join(potential_path, "trellis2", "renderers", "mesh_renderer.py")
    target_v1 = os.path.join(potential_path, "trellis", "renderers", "mesh_renderer.py")

    if os.path.exists(target_v2) or os.path.exists(target_v1):
        if potential_path not in sys.path: sys.path.insert(0, potential_path)
        try:
            try:
                from trellis2.renderers.mesh_renderer import MeshRenderer
            except ImportError:
                from trellis.renderers.mesh_renderer import MeshRenderer
            trellis_imported = True
            break
        except Exception:
            import_error_details = traceback.format_exc()

# --- A "LOPAKODÓ" ADAPTERÜNK ---
# Mivel ez sem MeshWithVoxel, sem MeshWithPbrMaterial típusú,
# a Trellis renderelője békén hagyja, nem futtat rajta veszélyes kódot,
# és simán visszaadja nekünk a vertex_attrs-t (az UV-t)!
class PyTorchMeshAdapter:
    def __init__(self, vertices, faces, vertex_attrs):
        self.vertices = vertices
        self.faces = faces
        self.vertex_attrs = vertex_attrs


class TrellisNativeTurntable:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trellis_mesh": ("*", ),
                "render_mode": (["Front", "Side", "Back", "Turntable"],),
                "resolution": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64}),
                "turntable_frames": ("INT", {"default": 30, "min": 1, "max": 120}),
                "camera_distance": ("FLOAT", {"default": 2.5, "min": 0.5, "max": 10.0}),
                "camera_elevation": ("FLOAT", {"default": 15.0, "min": -90.0, "max": 90.0}),
                "camera_fov": ("FLOAT", {"default": 40.0, "min": 1.0, "max": 120.0}),
                "ambient_light": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05}),
                "directional_light": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 5.0, "step": 0.1}),
                "light_dir_x": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0}),
                "light_dir_y": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0}),
                "light_dir_z": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0}),
                "bg_color": (["White", "Black", "Gray", "Transparent"],),
            },
            "optional": {
                "texture": ("*", ),
                # ÚJ: supersampling faktor. A renderelés ssaa-szoros felbontáson
                # történik, majd a KÉSZ (textúrázott + megvilágított) képet
                # skálázzuk le. Így az élsimítás a textúrázás UTÁN történik,
                # nem a nyers UV koordinátákon.
                # Opcionális, hogy a régebbi mentett workflow-k is betöltődjenek;
                # hiányzó input esetén a Python default (2) érvényesül.
                "ssaa": (["1", "2", "4"], {"default": "2"}),
                # ÚJ: seam-pixeleken (ahol az UV a képernyőn ugrik) nearest
                # mintavételre váltunk, hogy a bilineáris szűrés ne vérezzen
                # át a szomszédos UV-szigetről / háttérből.
                "seam_fix": ("BOOLEAN", {"default": True}),
            }
        }

    # ÚJ: normal_batch a VÉGÉRE kerül, nem a camera_json elé — így a meglévő
    # workflow-k kimeneti indexei (0,1,2) változatlanok maradnak.
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("image_batch", "single_image", "camera_json", "normal_batch")
    FUNCTION = "render_native"
    CATEGORY = "3D/Trellis"

    def get_camera_matrices(self, azimuth_deg, elevation_deg, radius, fov_deg):
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        x = radius * math.cos(el) * math.sin(az)
        y = radius * math.sin(el)
        z = radius * math.cos(el) * math.cos(az)
        cam_pos = torch.tensor([x, y, z], dtype=torch.float32)
        target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

        fwd = F.normalize(target - cam_pos, dim=0)
        rgt = F.normalize(torch.cross(fwd, up, dim=0), dim=0)
        dwn = -F.normalize(torch.cross(rgt, fwd, dim=0), dim=0)

        extr = torch.eye(4)
        extr[0, :3], extr[1, :3], extr[2, :3] = rgt, dwn, fwd
        extr[0, 3], extr[1, 3], extr[2, 3] = -torch.dot(rgt, cam_pos), -torch.dot(dwn, cam_pos), -torch.dot(fwd, cam_pos)

        foc = 0.5 / math.tan(math.radians(fov_deg) / 2)
        intr = torch.tensor([[foc, 0, 0.5], [0, foc, 0.5], [0, 0, 1]])
        return extr.cuda(), intr.cuda()

    @staticmethod
    def _uv_seam_mask(U, V, tex_h, tex_w):
        """Seam-pixelek detektálása: ahol az UV a szomszédos képernyő-pixelek
        között nagyot ugrik, ott a raszterizáló két különböző UV-sziget
        határán interpolált. Ezeket a pixeleket jelöljük meg."""
        # Adaptív küszöb: néhány texelnél nagyobb ugrás már seam-nek számít.
        thresh = max(4.0 / max(min(tex_h, tex_w), 1), 0.01)

        def grad_mag(A):
            g = torch.zeros_like(A)
            gx = (A[:, 1:] - A[:, :-1]).abs()
            gy = (A[1:, :] - A[:-1, :]).abs()
            g[:, :-1] = torch.maximum(g[:, :-1], gx)
            g[:, 1:] = torch.maximum(g[:, 1:], gx)
            g[:-1, :] = torch.maximum(g[:-1, :], gy)
            g[1:, :] = torch.maximum(g[1:, :], gy)
            return g

        seam = (grad_mag(U) > thresh) | (grad_mag(V) > thresh)
        # 1 pixeles dilatáció, hogy a seam közvetlen szomszédjait is elkapjuk
        seam = F.max_pool2d(seam.float().unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1)
        return seam.squeeze(0).squeeze(0) > 0.5

    def render_native(self, trellis_mesh, render_mode, resolution, turntable_frames, camera_distance, camera_elevation, camera_fov, ambient_light, directional_light, light_dir_x, light_dir_y, light_dir_z, bg_color, ssaa="2", seam_fix=True, texture=None):
        if not trellis_imported: raise RuntimeError(f"Hiba az importálásnál: {import_error_details}")

        mesh_data = trellis_mesh[0] if isinstance(trellis_mesh, list) else trellis_mesh
        if isinstance(mesh_data, dict) and "mesh" in mesh_data: mesh_data = mesh_data["mesh"]

        def prepare_texture(tex_input):
            if tex_input is None: return None
            if isinstance(tex_input, (list, tuple)): tex = tex_input[0]
            else: tex = tex_input
            if hasattr(tex, 'image'): tex = tex.image
            if not isinstance(tex, torch.Tensor): return None

            if tex.dim() == 4: tex = tex[0]
            if tex.shape[-1] in [1, 3, 4]: img_c = tex.permute(2, 0, 1)
            else: img_c = tex

            if img_c.shape[0] > 3: img_c = img_c[:3, ...]
            return img_c.float().cuda() if img_c.device.type != 'cuda' else img_c.float()

        v_np = np.array(mesh_data.vertices)
        f_np = np.array(mesh_data.faces)

        v_tensor = torch.from_numpy(v_np).float().cuda()
        f_tensor = torch.from_numpy(f_np).int().cuda()

        center = (v_tensor.max(0)[0] + v_tensor.min(0)[0]) / 2.0
        scale = (v_tensor.max(0)[0] - v_tensor.min(0)[0]).max()
        v_tensor = (v_tensor - center) / (scale if scale != 0 else 1.0)

        has_uv = hasattr(mesh_data, 'visual') and hasattr(mesh_data.visual, 'uv')
        has_texture = False
        img_tensor = None

        if texture is not None and has_uv:
            img_tensor = prepare_texture(texture)
            if img_tensor is not None: has_texture = True
        elif has_uv and hasattr(mesh_data.visual, 'material') and hasattr(mesh_data.visual.material, 'image') and mesh_data.visual.material.image is not None:
            pil_img = mesh_data.visual.material.image.convert("RGB")
            img_tensor = torch.from_numpy(np.array(pil_img) / 255.0).float().permute(2, 0, 1).cuda()
            has_texture = True

        if has_texture:
            uv_tensor = torch.from_numpy(np.array(mesh_data.visual.uv)).float().cuda()
            # 3 dimenziósra padoljuk, mert a renderelő kimenete [C, H, W]-ben adja vissza az attr-t.
            padded_uv = torch.cat([uv_tensor, torch.zeros_like(uv_tensor[:, :1])], dim=-1)
            mesh_to_render = PyTorchMeshAdapter(v_tensor, f_tensor, padded_uv)
        else:
            if hasattr(mesh_data, 'visual') and hasattr(mesh_data.visual, 'vertex_colors'):
                c = np.array(mesh_data.visual.vertex_colors[:, :3]) / 255.0
                vc_tensor = torch.from_numpy(c).float().cuda()
            else:
                vc_tensor = torch.full((len(v_tensor), 3), 0.7, dtype=torch.float32, device='cuda')
            mesh_to_render = PyTorchMeshAdapter(v_tensor, f_tensor, vc_tensor)

        # SSAA: nagyobb felbontáson renderelünk, a végén skálázunk le.
        ssaa_factor = int(ssaa)
        render_res = resolution * ssaa_factor

        # FONTOS: antialias = False!
        # Az élsimítás itt a NYERS vertex attribútumokat (az UV koordinátákat)
        # mosná össze a háromszögélek mentén. Egy UV-seam két oldalán az UV
        # teljesen máshova mutat az atlaszban, így az átlagolt UV a textúra
        # véletlenszerű pontjából mintázna -> ez okozta a látható seameket.
        # Az élsimítást helyette az SSAA végzi, a kész képen.
        renderer = MeshRenderer(
            rendering_options={"resolution": render_res, "antialias": False, "near": 0.1, "far": 100.0},
            device='cuda'
        )

        angles = [0.0] if render_mode == "Front" else [90.0] if render_mode == "Side" else [180.0] if render_mode == "Back" else [i * (360.0 / turntable_frames) for i in range(turntable_frames)]

        images = []
        normal_images = []
        camera_data_list = []

        l_vec = F.normalize(torch.tensor([light_dir_x, light_dir_y, light_dir_z], device='cuda').view(3, 1, 1), p=2, dim=0)
        bg_rgb = torch.tensor([1.0, 1.0, 1.0], device='cuda').view(3, 1, 1)
        if bg_color == "Black": bg_rgb = torch.tensor([0.0, 0.0, 0.0], device='cuda').view(3, 1, 1)
        elif bg_color == "Gray": bg_rgb = torch.tensor([0.5, 0.5, 0.5], device='cuda').view(3, 1, 1)

        for i, a in enumerate(angles):
            extr, intr = self.get_camera_matrices(a, camera_elevation, camera_distance, camera_fov)

            camera_data_list.append({
                "frame_id": i,
                "azimuth_angle": a,
                "extrinsics": extr.cpu().numpy().tolist(),
                "intrinsics": intr.cpu().numpy().tolist()
            })

            # CSAK az "attr" (ami most az UV-t tartalmazza) és a "normal" kell.
            # Ezzel kikerüljük a Trellis PBR fagyásait.
            out = renderer.render(mesh=mesh_to_render, extrinsics=extr, intrinsics=intr, return_types=["attr", "normal"])

            if has_texture:
                uv_map = out['attr']
                U, V = uv_map[0, ...], uv_map[1, ...]
                grid_x, grid_y = U * 2.0 - 1.0, 1.0 - 2.0 * V
                grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                # Pytorch natív textúra-illesztés
                albedo = F.grid_sample(img_tensor.unsqueeze(0), grid, mode='bilinear', padding_mode='border', align_corners=False).squeeze(0)

                if seam_fix:
                    # A seam-pixeleken (ahol az UV a képernyőn ugrik) a bilineáris
                    # szűrés a szomszédos UV-sziget / háttér texeleit is bekeverné.
                    # Ott inkább nearest mintát használunk.
                    tex_h, tex_w = img_tensor.shape[-2], img_tensor.shape[-1]
                    seam_mask = self._uv_seam_mask(U, V, tex_h, tex_w)
                    if seam_mask.any():
                        albedo_nearest = F.grid_sample(img_tensor.unsqueeze(0), grid, mode='nearest', padding_mode='border', align_corners=False).squeeze(0)
                        albedo = torch.where(seam_mask.unsqueeze(0), albedo_nearest, albedo)
            else:
                albedo = out['attr']

            norm = F.normalize((out['normal'] * 2.0) - 1.0, p=2, dim=0)
            diff = torch.clamp(torch.sum(norm * l_vec, dim=0, keepdim=True), min=0.0)
            lit_img = albedo * (ambient_light + (diff * directional_light))
            mask = (out['normal'].sum(dim=0, keepdim=True) != 0).float()

            # ÚJ: normal pass. A renderer 'normal' kimenete már [0..1]-be van
            # kódolva (a szokásos n*0.5+0.5), ezért itt NEM kódoljuk újra —
            # ez a kép közvetlenül egy normal map nézet. A háttér a semleges
            # (0.5, 0.5, 1.0), vagyis "kifelé néző" normális, nem fekete: egy
            # fekete háttér a downstream node-okban valódi normálisnak látszik.
            neutral = torch.tensor([0.5, 0.5, 1.0], device='cuda').view(3, 1, 1)
            normal_img = (out['normal'] * mask) + (neutral * (1.0 - mask))

            final_img = (lit_img * mask) + (bg_rgb * (1.0 - mask)) if bg_color != "Transparent" else lit_img * mask

            # SSAA leskálázás: az élsimítás itt, a KÉSZ képen történik.
            if ssaa_factor > 1:
                final_img = F.avg_pool2d(final_img.unsqueeze(0), kernel_size=ssaa_factor).squeeze(0)
                # A normálisokat is le kell skálázni, de átlagolás után újra
                # normalizálni kell: két szomszédos normális átlaga rövidebb
                # egységvektornál, és ez sötét szegélyt hagy az éleken.
                normal_img = F.avg_pool2d(normal_img.unsqueeze(0), kernel_size=ssaa_factor).squeeze(0)
                centred = (normal_img * 2.0) - 1.0
                centred = F.normalize(centred, p=2, dim=0, eps=1e-6)
                normal_img = (centred + 1.0) * 0.5

            images.append(final_img.detach().cpu().clamp(0, 1).permute(1, 2, 0))
            normal_images.append(normal_img.detach().cpu().clamp(0, 1).permute(1, 2, 0))

        batch = torch.stack(images)
        normal_batch = torch.stack(normal_images)
        camera_json_str = json.dumps({"camera_frames": camera_data_list}, indent=4)

        return (batch, images[0].unsqueeze(0), camera_json_str, normal_batch)
