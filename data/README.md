# Data preparation

All paths below are relative to the Scale3DVG repository root.

## Queries and scene metadata

Inference and evaluation require the parsed validation queries for the dataset you want to run. Place the corresponding JSON file at the path shown below.

| Dataset | Parsed queries |
| --- | --- |
| Nr3D | `data/nr3d/nr3d_val.json` |
| ScanRefer | `data/scanrefer/scanrefer_val.json` |

The repository includes the [ScanNet validation scene list](scannetv2_val.txt) and [axis alignment matrices](scans_axis_alignment_matrices.json) used to align and render scene meshes.

## ScanNet scenes

Follow the [preprocessing guide](../preprocess/README.md) to request ScanNet access, download scenes with [download-scannet.py](../preprocess/download-scannet.py), extract RGB-D frames and camera poses, and render panoramic views.

The default ScanNet root is `data/ScanNet/`. If you store ScanNet elsewhere, set the following variables in the shell where you run Scale3DVG.

```bash
export SCANNET_DATA_DIR=/path/to/ScanNet
export SCALE3DVG_SCANNET_ROOT="$SCANNET_DATA_DIR/scans"
```

Preprocessing uses `SCANNET_DATA_DIR`. Inference and evaluation use `SCALE3DVG_SCANNET_ROOT`, the directory containing the individual scene folders.

For each scene, evaluation reads the following files from `scans/{scene_id}/` under the ScanNet root.

- `{scene_id}_vh_clean_2.ply`
- `{scene_id}_vh_clean_2.0.010000.segs.json`
- `{scene_id}.aggregation.json`
- `{scene_id}.txt`

Panorama projection also reads camera parameters from `{scene_id}.txt`.

## Mask3D proposals

For evaluation with proposal matching, download the [preprocessed Object Lookup Table](https://github.com/user-attachments/files/18056532/seeground_object_lookup_table.zip) provided by [SeeGround](https://github.com/iris0329/SeeGround#4-data-processing). Extract the archive under `data/` so the per-scene files follow this layout.

```text
data/seeground_object_lookup_table/
├── nr3d/pred/{scene_id}.json
└── scanrefer/pred/{scene_id}.json
```

If you extract the archive elsewhere, set `SCALE3DVG_MASK3D_LOOKUP_ROOT` to the directory containing both dataset folders. Alternatively, pass the dataset folder directly to the evaluation script, for example `--lookup_table /path/to/seeground_object_lookup_table/nr3d`.

To evaluate the predicted ScanRefer boxes directly, run the following command.

```bash
python evaluation/scanrefer/evaluate_scanrefer.py --no_proposal_matching
```
