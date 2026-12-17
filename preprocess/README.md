# ScanNet preprocessing

Run these commands from the `Scale3DVG` project root. Obtain ScanNet access under the [official terms](https://github.com/ScanNet/ScanNet#scannet-data) before downloading data. The downloader is adapted from the [official ScanNet script](https://kaldir.vc.in.tum.de/scannet/download-scannet.py); its code license is reproduced in [SCANNET_LICENSE.md](SCANNET_LICENSE.md).

Install Python 3.11, a PyTorch build compatible with your GPU, and [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md). The remaining preprocessing packages are `numpy`, `Pillow`, `plyfile`, `tqdm`, and `imageio`. The mesh renderer requires PyTorch3D. The `data/scannetv2_val.txt` scene list and `data/scans_axis_alignment_matrices.json` alignment metadata are included in this release.

The default ScanNet root is `data/ScanNet/`. Set `SCANNET_DATA_DIR` or pass `--scannet_root` / `--scannet-root` to use another location. The download command itself requires `--out_dir`:

```bash
python preprocess/download-scannet.py --out_dir data/ScanNet --id scene0011_00
python preprocess/download-scannet.py --out_dir data/ScanNet --label_map
python preprocess/extract_posed_image.py --scene_id scene0011_00
printf 'scene0011_00\n' > /tmp/scale3dvg_one_scene.txt
bash preprocess/scripts/render_views_class_based/render_views.sh --scene-list /tmp/scale3dvg_one_scene.txt
```

`extract_posed_image.py` reads `.sens` files from `data/ScanNet/scans/` and writes RGB frames, depth, poses, and intrinsics to `data/posed_images/`. It samples every 20th frame by default. The renderer aligns ScanNet meshes using `data/scans_axis_alignment_matrices.json` and writes five views plus a stitched image under `preprocess/scripts/data/scannet_class_based/`. Generated meshes and images are excluded from version control.

The reproduction setting filters ceiling faces using ScanNet semantic labels and the `scannetv2-labels.combined.tsv` label map. The renderer requires both files and reports an error when either is missing. The optional `--no_filter_ceiling` flag on `render_multi_views.py` changes the resulting images.
