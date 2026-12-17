"""ScanNet mesh preprocessing utilities."""

import os
import json
import math
import torch
import numpy as np
import imageio.v2 as imageio
from PIL import Image

try:
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        PerspectiveCameras,
        look_at_view_transform,
        MeshRenderer,
        MeshRasterizer,
        RasterizationSettings,
        HardPhongShader,
        SoftSilhouetteShader,
        BlendParams,
        DirectionalLights,
        PointLights,
        TexturesVertex,
    )
    PYTORCH3D_AVAILABLE = True
except ImportError:
    PYTORCH3D_AVAILABLE = False
    print("Warning: PyTorch3D not available. Mesh rendering will not work.")

from plyfile import PlyData

def load_mesh_data(scan_data_file):
    """Load mesh data."""

    if not PYTORCH3D_AVAILABLE:
        return None, None, None

    try:
        data = PlyData.read(scan_data_file)

        x = np.asarray(data.elements[0].data["x"])
        y = np.asarray(data.elements[0].data["y"])
        z = np.asarray(data.elements[0].data["z"])

        try:
            red = np.asarray(data.elements[0].data["red"])
            green = np.asarray(data.elements[0].data["green"])
            blue = np.asarray(data.elements[0].data["blue"])
            colors = np.stack([red, green, blue], axis=1)
        except KeyError:

            colors = np.ones((len(x), 3), dtype=np.uint8) * 200

        vertices = np.stack([x, y, z], axis=1)

        faces = None
        if len(data.elements) > 1:
            face_data = data.elements[1].data["vertex_indices"]
            faces_list = []
            for f in face_data:
                f_arr = np.array(f, dtype=np.int64)
                if len(f_arr) == 3:
                    faces_list.append(f_arr)
                elif len(f_arr) == 4:

                    faces_list.append(f_arr[:3])
                    faces_list.append(np.array([f_arr[0], f_arr[2], f_arr[3]], dtype=np.int64))
                elif len(f_arr) > 4:

                    faces_list.append(f_arr[:3])

            if faces_list:
                faces = np.array(faces_list, dtype=np.int64)
            else:
                faces = None

        return vertices, colors, faces
    except Exception as e:
        print(f"Error loading {scan_data_file}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def create_mesh_from_vertices_faces(vertices, colors, faces, device='cuda', auto_scale=False):
    """Create mesh from vertices faces."""

    if not PYTORCH3D_AVAILABLE:
        return None

    if auto_scale:
        center = vertices.mean(axis=0)
        bounds = vertices.max(axis=0) - vertices.min(axis=0)
        max_bound = max(bounds)

        target_scale = 3.0
        if max_bound > 0.1:
            scale = target_scale / max_bound
            vertices = (vertices - center) * scale
        else:
            vertices = vertices - center

    verts = torch.tensor(vertices, dtype=torch.float32, device=device)
    faces_tensor = torch.tensor(faces, dtype=torch.int64, device=device)

    if colors.max() > 1.0:
        colors_norm = colors.astype(np.float32) / 255.0
    else:
        colors_norm = colors.astype(np.float32)

    textures = TexturesVertex(verts_features=[torch.tensor(colors_norm, dtype=torch.float32, device=device)])

    mesh = Meshes(
        verts=[verts],
        faces=[faces_tensor],
        textures=textures
    )

    return mesh

def create_mesh_renderer(
    cameras,
    image_size=1024,
    blur_radius=0.0,
    faces_per_pixel=1,
    background_color=(1.0, 1.0, 1.0),
    light_position=[[0.0, 0.0, -5.0]],
    ambient_color=[[1.0, 1.0, 1.0]],
    diffuse_color=[[1.0, 1.0, 1.0]],
    specular_color=[[0.5, 0.5, 0.5]],
):
    """Create mesh renderer."""

    if not PYTORCH3D_AVAILABLE:
        return None

    lights = PointLights(
        device=cameras.device,
        location=torch.tensor(light_position, dtype=torch.float32),
        ambient_color=torch.tensor(ambient_color, dtype=torch.float32),
        diffuse_color=torch.tensor(diffuse_color, dtype=torch.float32),
        specular_color=torch.tensor(specular_color, dtype=torch.float32),
    )

    raster_settings = RasterizationSettings(
        image_size=image_size,
        blur_radius=blur_radius,
        faces_per_pixel=faces_per_pixel,
    )

    blend_params = BlendParams(
        sigma=1e-4 if blur_radius > 0 else 0.0,
        gamma=1e-4 if blur_radius > 0 else 0.0,
        background_color=background_color,
    )

    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=cameras,
            raster_settings=raster_settings
        ),
        shader=HardPhongShader(
            device=cameras.device,
            cameras=cameras,
            lights=lights,
        )
    )

    return renderer

def setup_multi_view_cameras(
    vertices,
    center=None,
    image_size=1024,
    elev_range=(0, 45, -45),
    azim_range=(0, -45, 45),
    device='cuda',
    auto_scale=True,
):
    """Setup multi view cameras."""

    if not PYTORCH3D_AVAILABLE:
        return {}

    if center is None:
        center = vertices.mean(axis=0)

    bounds = vertices.max(axis=0) - vertices.min(axis=0)
    max_bound = max(bounds[0], bounds[1], bounds[2])

    target_scale = 3.0
    scale_factor = target_scale / max_bound if max_bound > 0.1 else 1.0

    focal_length = 2.0

    scaled_max_bound = max_bound * scale_factor
    fov_rad = 2 * math.atan(1.0 / focal_length)
    camera_dist = (scaled_max_bound / 2) / math.tan(fov_rad / 2) if scaled_max_bound > 0.1 else 10.0

    if auto_scale:

        center_list = [0.0, 0.0, 0.0]
    else:

        center_list = [float(center[0]), float(center[1]), float(center[2])] if center is not None else [0.0, 0.0, 0.0]

    focal_length_tensor = torch.tensor([[focal_length, focal_length]], dtype=torch.float32, device=device)
    principal_point = torch.tensor([[0.0, 0.0]], dtype=torch.float32, device=device)

    cameras_dict = {}

    # Top view: elev=0, azim=0
    R, T = look_at_view_transform(
        dist=camera_dist, elev=0.0, azim=0.0,
        at=(center_list,),
        up=((0, 1, 0),)
    )
    cameras_dict['top'] = PerspectiveCameras(
        device=device, R=R, T=T,
        focal_length=focal_length_tensor, principal_point=principal_point
    )

    # Left view: elev=0, azim=-45
    R, T = look_at_view_transform(
        dist=camera_dist, elev=0.0, azim=-45.0,
        at=(center_list,),
        up=((1, 0, 0),)
    )
    cameras_dict['left'] = PerspectiveCameras(
        device=device, R=R, T=T,
        focal_length=focal_length_tensor, principal_point=principal_point
    )

    # Right view: elev=0, azim=45
    R, T = look_at_view_transform(
        dist=camera_dist, elev=0.0, azim=45.0,
        at=(center_list,),
        up=((-1, 0, 0),)
    )
    cameras_dict['right'] = PerspectiveCameras(
        device=device, R=R, T=T,
        focal_length=focal_length_tensor, principal_point=principal_point
    )

    # Up view: elev=45, azim=0
    R, T = look_at_view_transform(
        dist=camera_dist, elev=45.0, azim=0.0,
        at=(center_list,),
        up=((0, -1, 0),)
    )
    cameras_dict['up'] = PerspectiveCameras(
        device=device, R=R, T=T,
        focal_length=focal_length_tensor, principal_point=principal_point
    )

    # Down view: elev=-45, azim=0
    R, T = look_at_view_transform(
        dist=camera_dist, elev=-45.0, azim=0.0,
        at=(center_list,),
        up=((0, 1, 0),)
    )
    cameras_dict['down'] = PerspectiveCameras(
        device=device, R=R, T=T,
        focal_length=focal_length_tensor, principal_point=principal_point
    )

    return cameras_dict

def render_mesh_to_image(mesh, cameras, image_size=1024, background_color=(1.0, 1.0, 1.0)):
    """Render mesh to image."""

    if not PYTORCH3D_AVAILABLE or mesh is None:
        return None

    renderer = create_mesh_renderer(
        cameras,
        image_size=image_size,
        background_color=background_color,
    )

    with torch.no_grad():
        images = renderer(mesh)

    rgba_tensor = images[0, ...].cpu().numpy()  # (H, W, 4)

    rgb_tensor = rgba_tensor[..., :3]  # (H, W, 3)
    alpha_tensor = rgba_tensor[..., 3:]  # (H, W, 1)

    # result = foreground * alpha + background * (1 - alpha)
    background = np.array(background_color).reshape(1, 1, 3)
    blended = rgb_tensor * alpha_tensor + background * (1 - alpha_tensor)

    blended = np.clip(blended, 0, 1)
    image_tensor = (blended * 255).astype(np.uint8)
    pil_image = Image.fromarray(image_tensor)

    return pil_image

def render_mesh_views(
    mesh_file,
    output_dir,
    scene_id=None,
    image_size=1024,
    views=['top', 'left', 'right', 'up', 'down'],
    background_color=(1.0, 1.0, 1.0),
    save_stitched=True,
    device='cuda'
):
    """Render mesh views."""

    if not PYTORCH3D_AVAILABLE:
        print("Error: PyTorch3D is not available")
        return None, None

    vertices, colors, faces = load_mesh_data(mesh_file)

    if vertices is None or faces is None:
        print(f"Warning: Failed to load mesh or no faces found in {mesh_file}")
        return None, None

    if scene_id is None:
        scene_id = os.path.splitext(os.path.basename(mesh_file))[0]
    scene_output_dir = os.path.join(output_dir, scene_id)
    os.makedirs(scene_output_dir, exist_ok=True)

    vertices_center = vertices.mean(axis=0)

    mesh = create_mesh_from_vertices_faces(vertices, colors, faces, device=device)

    cameras_dict = setup_multi_view_cameras(
        vertices,
        center=vertices_center,
        image_size=image_size,
        device=device
    )

    renderer = create_mesh_renderer(
        cameras_dict['top'],
        image_size=image_size,
        background_color=background_color,
    )

    output_paths = {}
    for view_name in views:
        if view_name not in cameras_dict:
            continue

        cameras = cameras_dict[view_name]

        with torch.no_grad():
            images = renderer(mesh, cameras=cameras)

        image_tensor = images[0, ..., :3].cpu().numpy()
        image_tensor = (np.clip(image_tensor, 0, 1) * 255).astype(np.uint8)
        pil_image = Image.fromarray(image_tensor)

        output_path = os.path.join(scene_output_dir, f"_mesh_{view_name}.png")
        pil_image.save(output_path, quality=95)
        output_paths[view_name] = output_path
        print(f"  [{scene_id}] Saved {view_name} view: {output_path}")

    if save_stitched:
        images_list = [Image.open(path) for path in output_paths.values()]
        total_width = len(images_list) * image_size
        stitched = Image.new('RGB', (total_width, image_size))

        for i, img in enumerate(images_list):
            stitched.paste(img, (i * image_size, 0))

        stitched_path = os.path.join(scene_output_dir, "stitched_horizontal.png")
        stitched.save(stitched_path, quality=95)
        output_paths['stitched'] = stitched_path
        print(f"  [{scene_id}] Saved stitched view: {stitched_path}")

    return output_paths, mesh

def batch_render_meshes(
    mesh_dir,
    output_dir,
    scene_ids=None,
    image_size=1024,
    views=['top', 'left', 'right', 'up', 'down'],
    background_color=(1.0, 1.0, 1.0),
    resume=True,
    device='cuda'
):
    """Batch render meshes."""

    if not PYTORCH3D_AVAILABLE:
        print("Error: PyTorch3D is not available")
        return None

    os.makedirs(output_dir, exist_ok=True)

    if scene_ids is None:
        scene_ids = [
            f[:-4] for f in os.listdir(mesh_dir)
            if f.endswith('.ply')
        ]
        scene_ids = sorted(scene_ids)

    print(f"Rendering {len(scene_ids)} scenes using Mesh renderer...")
    print(f"Mesh directory: {mesh_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Image size: {image_size}x{image_size}")
    if resume:
        print("Resume mode: enabled (skipping completed scenes)")
    print("-" * 50)

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for i, scene_id in enumerate(scene_ids):

        if resume:
            scene_output_dir = os.path.join(output_dir, scene_id)
            expected_views = [f"_mesh_{v}.png" for v in views]
            all_exist = all(
                os.path.exists(os.path.join(scene_output_dir, v))
                for v in expected_views
            )
            if all_exist:
                skipped_count += 1
                print(f"[{i+1}/{len(scene_ids)}] Skipping {scene_id} (already completed)")
                continue

        print(f"[{i+1}/{len(scene_ids)}] Processing scene: {scene_id}")

        mesh_file = os.path.join(mesh_dir, f"{scene_id}.ply")

        if not os.path.exists(mesh_file):
            print(f"Warning: {mesh_file} not found, skipping...")
            failed_count += 1
            continue

        try:
            output_paths, _ = render_mesh_views(
                mesh_file=mesh_file,
                output_dir=output_dir,
                scene_id=scene_id,
                image_size=image_size,
                views=views,
                background_color=background_color,
                save_stitched=True,
                device=device
            )

            if output_paths:
                success_count += 1
        except Exception as e:
            print(f"Error processing {scene_id}: {e}")
            import traceback
            traceback.print_exc()
            failed_count += 1

    print("-" * 50)
    print(f"Done! Successfully rendered {success_count}/{len(scene_ids)} scenes.")
    if skipped_count > 0:
        print(f"Skipped {skipped_count} already completed scenes.")
    if failed_count > 0:
        print(f"Failed {failed_count} scenes.")
    print(f"Output saved to: {output_dir}")

    return {
        'total': len(scene_ids),
        'success': success_count,
        'skipped': skipped_count,
        'failed': failed_count
    }

def render_mesh_with_vertex_colors(vertices, colors, faces, cameras, image_size=1024, background_color=(1.0, 1.0, 1.0), device='cuda'):
    """Render mesh with vertex colors."""

    mesh = create_mesh_from_vertices_faces(vertices, colors, faces, device=device)
    return render_mesh_to_image(mesh, cameras, image_size, background_color)

def check_kaolin_available():
    """Check kaolin available."""
    try:
        import kaolin
        return True
    except ImportError:
        return False

def check_open3d_available():
    """Check open3d available."""
    try:
        import open3d as o3d
        return True
    except ImportError:
        return False

def render_mesh_with_open3d(mesh_file, output_path, view_params=None):
    """Render mesh with open3d."""

    if not check_open3d_available():
        print("Warning: Open3D not available")
        return False

    import open3d as o3d

    try:

        mesh = o3d.io.read_triangle_mesh(mesh_file)

        if not mesh.has_vertex_colors():

            mesh.paint_uniform_color([0.8, 0.8, 0.8])

        if view_params is None:
            bbox = mesh.get_axis_aligned_bounding_box()
            center = bbox.get_center()
            radius = bbox.get_max_extent() * 0.5
            eye = center + np.array([radius, radius, radius])
            view_params = {
                'eye': eye.tolist(),
                'center': center.tolist(),
                'up': [0, 1, 0],
                'fov': 60
            }

        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)
        vis.add_geometry(mesh)

        ctr = vis.get_view_control()
        ctr.set_front(view_params.get('front', [0, 0, -1]))
        ctr.set_lookat(view_params.get('center', [0, 0, 0]))
        ctr.set_up(view_params.get('up', [0, 1, 0]))
        ctr.set_zoom(0.5)

        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(output_path)
        vis.destroy_window()

        return True
    except Exception as e:
        print(f"Error rendering with Open3D: {e}")
        return False

if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser(description="Render Mesh views using PyTorch3D")
    parser.add_argument('--mesh_dir', type=str, required=True,
                        help="Directory containing mesh PLY files")
    parser.add_argument('--output_dir', type=str, required=True,
                        help="Output directory for rendered views")
    parser.add_argument('--image_size', type=int, default=1024,
                        help="Output image size (default: 1024)")
    parser.add_argument('--device', type=str, default='cuda',
                        help="Device to use (default: cuda)")
    parser.add_argument('--no_resume', action='store_true',
                        help="Disable resume mode")

    args = parser.parse_args()

    batch_render_meshes(
        mesh_dir=args.mesh_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        resume=not args.no_resume,
        device=args.device
    )
