# Model weights

Download the following models before running the ScanRefer or Nr3D experiments. Scale3DVG does not include model weights.

| Model | Role in Scale3DVG |
| --- | --- |
| [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | View and instance verification |
| [CLIP ViT-L/14@336px](https://huggingface.co/openai/clip-vit-large-patch14-336) | Frame retrieval and verification |
| [SAM 3](https://huggingface.co/facebook/sam3) | Instance segmentation |

## Configure local paths

Set each environment variable to the directory containing the corresponding model. Replace the example paths with your local paths before running inference.

```bash
export SCALE3DVG_QWEN_MODEL=/path/to/Qwen3-VL-32B-Instruct
export SCALE3DVG_CLIP_MODEL=/path/to/clip-vit-large-patch14-336
export SCALE3DVG_SAM3_MODEL=/path/to/sam3
```

Keep the downloaded weights outside version control.
