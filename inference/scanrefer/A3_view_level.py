"""Use a vision-language model to select a scene view and a reference frame for each query."""

import os
import sys
import json
import logging
import argparse
import base64
import shutil
import signal
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from PIL import Image

try:
    from openai import OpenAI
except ImportError:
    print("Install openai package: pip install openai")
    sys.exit(1)


# ============================================================================
# ============================================================================
_SHOULD_STOP = False

def _check_stop():
    return _SHOULD_STOP


# ============================================================================
# ============================================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

BATCH_VERIFICATION_PATH = os.path.join(_SCRIPT_DIR, 'outputs', 'batch_verification_clip_LaZSL_ddl.json')
STEP1_PARSED_RESULTS_PATH = os.path.join(_PROJECT_ROOT, 'data', 'scanrefer', 'scanrefer_val.json')

OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, 'outputs', 'A3_view_level')
RESULTS_JSON_PATH = os.path.join(OUTPUT_ROOT, 'results.json')

PANO_OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, 'test_panorama_output', 'vlm_pano_enhance_api')

_INFERENCE_ROOT = os.path.dirname(_SCRIPT_DIR)
if _INFERENCE_ROOT not in sys.path:
    sys.path.insert(0, _INFERENCE_ROOT)
from common.panorama_projection_utils import (
    load_panoramic_views,
    project_single_frame_mask,
    project_multi_frames_ids,
    VIEW_ORDER,
)

# ============================================================================
# ============================================================================
_DASHSCOPE_API_CONFIG = {
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
    "model": "qwen3.6-plus",
    "timeout": 120,
}

_openai_client = None

def get_openai_client() -> OpenAI:
    """Get the DashScope client using credentials from the environment."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(
            api_key=_DASHSCOPE_API_CONFIG["api_key"],
            base_url=_DASHSCOPE_API_CONFIG["base_url"],
        )
    return _openai_client


# ============================================================================
# ============================================================================
_LOCAL_VLM_CONFIG = {
    "model_path": os.environ.get(
        "SCALE3DVG_QWEN_MODEL",
        os.path.join(_PROJECT_ROOT, "model_weights", "Qwen3-VL-32B-Instruct"),
    ),
    "device": "cuda",
    "use_local_vlm": True,
    "load_in_4bit": False,
    "load_in_8bit": False,
}

_QWEN_MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"

_vlm_pipeline = None

LOG_FILE = os.path.join(_SCRIPT_DIR, 'A3_vlm_scene_verify_v3_LaZSLv10_1_of_3_api.log')


# ============================================================================
# ============================================================================

def setup_logger(name: str = 'A3_VLM_Score') -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    file_handler = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    ))
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


logger = setup_logger()


# ============================================================================
# ============================================================================

VLM_SCORE_SYSTEM_PROMPT = """
You are a visual filtering assistant. Your goal is to determine if the **Target Object** described in the user's query is visible in the provided image.

You will receive:
1. **Raw Query**: The natural language description.
2. **Parsed Query**: A JSON object containing:
   - `target_class`: The category of the main object (e.g., "chair").
   - `attributes`: Visual properties (e.g., "brown", "wooden").
   - `conditions`: Spatial or relational constraints (e.g., "next to the table", "closest to the door").
3. **Image**: The current visual frame to analyze.

### Evaluation Steps

1. **Step 1: Target Detection (The Strict Gatekeeper)**
   - **Focus ONLY on the `target_class`.** Is this specific object visible in the image?
     - If **NO**: The score MUST be exactly **0.0**. Stop here.
     - If **YES**: Proceed to Step 2.

2. **Step 2: Context & Reference Verification**
   - Check the `conditions` regarding other objects (Reference Objects).
   - Are the reference objects mentioned (e.g., "the table", "the door", "the tv", "the microwave") visible?
     - If a reference object is **MISSING**: The score must be low (0.1 - 1.9), because the context is incomplete.
     - If reference objects are **PRESENT**: Proceed to verify the spatial relationship (e.g., is it actually "left of" the reference?).

3. **Step 3: Attribute Matching**
   - Evaluate visual details (color, shape, state).

### Confidence Score Scale (Float)

- **0.0**: **Target Absent**.
  - The `target_class` itself is NOT visible in the image.

- **0.1 - 1.9**: **Present, but Context Missing / Strong Mismatch**.
  - The `target_class` IS visible.
  - **HOWEVER**, a required reference object is MISSING (e.g., query says "chair under the tv", image has chair but NO tv).
  - OR, the attributes/spatial relations are completely wrong.

- **2.0 - 2.9**: **Present, Low Match**.
  - Target and Reference objects are BOTH visible.
  - However, the spatial relation is wrong (e.g., "left of" instead of "right of") or attributes differ significantly.

- **3.0 - 3.9**: **Present, Partial Match / Ambiguous**.
  - Objects are present. Some details match, but others are unclear, occluded, or neutral.

- **4.0 - 4.9**: **Present, High Match**.
  - All objects present. Aligns well with most attributes and conditions.

- **5.0**: **Present, Perfect Match**.
  - Target visible, References visible, and all `attributes` AND `conditions` are perfectly satisfied.

### Output Format
You must return a strict JSON object containing the following fields:
- `is_present`: (Boolean) True if score > 0.0, False if score is 0.0.
- `score`: (Float) The confidence score between 0.0 and 5.0.

### Example
**Image**: Shows a table and a door, but NO chair is visible.
**Query**: "the brown chair next to the table"
**Parsed Query**: {"target_class": "chair", "conditions": ["next to table"]}
**Output**:
{
  "is_present": false,
  "score": 0.0
}

CRITICAL: Output ONLY valid, raw JSON. Do NOT wrap the JSON in Markdown code blocks (e.g., do not use ```json or ```). Start directly with `{` and end with `}`.
"""


# ============================================================================
# ============================================================================

VLM_SELECT_BEST_FRAME_PROMPT = """
You are an expert at selecting the optimal view of an object from multiple candidate frames.

## Your Task
Given multiple candidate frames that have **EQUAL high scores** in initial evaluation, select the **ONE best frame** that most effectively helps identify and locate the target object described in the query.

## Selection Criteria (Priority Order)

### 1. Target Visibility (CRITICAL - Highest Priority)
- Is the **target object** clearly visible and **fully unobstructed**?
- Is the target **not significantly occluded** by other objects?
- Is the target **well-centered** and prominent in the frame?
- Frames where the target is partially cut off, heavily overlapped, or very small should be deprioritized.

### 2. Context Completeness (High Priority)
- Are the **reference objects** (mentioned in conditions) visible and identifiable?
- Can you verify the **spatial relationships** (e.g., "left of", "above", "near")?
- Frames with complete context help confirm the target's identity.

### 3. Attribute Clarity (Medium Priority)
- Are the **visual attributes** (color, shape, state, etc.) clearly discernible?
- Does the frame clearly show the distinguishing features mentioned in the query?

## Candidate Frames
You will receive **N images** labeled: Image 1, Image 2, ... Image N.
All images are shown in a grid layout for comparison.

## Output Format
You MUST return a strict JSON object:
{
  "selected_index": <integer, 0-based index of the selected frame (0 = Image 1, 1 = Image 2, etc.)>,
  "reason": "<brief explanation in English, 1-2 sentences maximum>"
}

## Important Rules
- You MUST select exactly ONE frame.
- If multiple frames are equally good, choose the one with the clearest target visibility.
- If all frames are equally poor, select the least bad one.
- Do NOT output any additional text outside the JSON.

## Example
**Query**: "the red chair next to the table"
**Images**: [Image 1, Image 2, Image 3]
**Output**:
{
  "selected_index": 1,
  "reason": "Image 2 shows the red chair clearly centered and unobstructed, with the table visible on the right for context."
}

CRITICAL: Output ONLY valid, raw JSON. Do NOT wrap the JSON in Markdown code blocks.
Start directly with `{` and end with `}`.
"""


# ============================================================================
# ============================================================================

VLM_SELECT_BEST_PANO_VIEW_PROMPT = """
You are an expert at selecting the best viewing angle for understanding a 3D scene.

## Your Task
Given 5 different views of the same scene and a query description, select the ONE view that BEST shows the target object and its spatial relationships as described in the query.

## Input Information
- **Query**: Natural language description of the target object
- **Parsed Query** (JSON):
  - `target_class`: Object category (e.g., "chair", "monitor", "window")
  - `attributes`: Visual appearance (e.g., "brown", "wooden", "tall")
  - `conditions`: Spatial position and relational constraints (e.g., "next to the table", "on the ceiling", "leftmost")

## View Types
The 5 views are all bird's-eye perspectives looking at the scene center:
- **Top**: OVERHEAD VIEW - directly above (bird's-eye/zenith perspective, like looking straight down from directly above)
- **Left**: Left-side perspective (from left front, 45-degree oblique view)
- **Right**: Right-side perspective (from right front, 45-degree oblique view)
- **Up**: Front-side perspective (from front, 45-degree oblique view)
- **Down**: Back-side perspective (from back, 45-degree oblique view)

All views are oblique top-down perspectives, like a drone circling around and photographing a target on the ground from different angles, with Top being directly overhead.

## Selection Criteria
**PRIORITY RULE: Always prefer the Top (overhead) view first, UNLESS it has problems.**

1. **Default Choice: Top View** - The Top view shows the most complete spatial layout from directly above, making it easiest to understand object positions, relationships, and navigation paths. **Select Top as the default choice.**

2. **When to Switch to Other Views** - Only consider other views (Left/Right/Up/Down) when:
   - The target object is **occluded or hidden** in the Top view
   - The **spatial relationships** (e.g., "left of", "in front of", "behind") are **unclear** in Top view
   - The target object or its relationships are **better visible** from a specific angle

3. **Selection Criteria** (when not using Top):
   - Select the view where the target object appears **most clearly and completely**
   - Select the view where **spatial relationships** are **most evident**
   - Select the view showing **distinguishing attributes** (color, size, position) best

**Decision Process**: 
1. First, check if Top view clearly shows the target object AND its spatial relationships
2. If YES → Select "top"
3. If NO → Examine other 4 views and select the best one

## Output Format
Return a strict JSON object:
{
  "selected_view": "<one of: top, left, right, up, down>",
  "reason": "<1-2 sentences explaining why this view is better than Top (if not top) or why Top works well (if top)>"
}

## Important
- **Start with Top view** - it provides the clearest bird's-eye spatial overview
- Only deviate to other views if Top has clear deficiencies
- Do NOT arbitrarily prefer other views - Top is almost always the best for spatial understanding

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""


# ============================================================================
# ============================================================================

VLM_SCORE_WITH_PANO_PROMPT = """
You are a visual filtering assistant. Your goal is to determine if the **Target Object** described in the user's query is visible in the provided image.

## Input Images
You will receive **TWO images**:
1. **Image 1 (Left/Top)**: The camera frame - the direct view from the camera
2. **Image 2 (Right/Bottom)**: A panoramic view with **semi-transparent green overlay** showing the spatial location of the camera frame

## Understanding the Panoramic View
- The panoramic view shows the **entire scene from a different angle** (bird's eye or other perspective)
- **Green highlighted area**: This is the region in the panoramic view that corresponds to Image 1
- Use the panoramic view to understand **where the camera frame is located in the overall scene**
- The spatial context from the panoramic view helps verify if the target object makes sense in this location

## Parsed Query (JSON)
- `target_class`: The category of the main object (e.g., "chair").
- `attributes`: Visual properties (e.g., "brown", "wooden").
- `conditions`: Spatial or relational constraints (e.g., "next to the table", "closest to the door").

### Evaluation Steps

1. **Step 1: Target Detection**
   - Look at **Image 1** (camera frame). Is the target object visible?
   - If **NO**: Score = 0.0. Stop here.

2. **Step 2: Spatial Context Verification**
   - Look at **Image 2** (panoramic view with green overlay)
   - The green area shows where Image 1 is positioned in the scene
   - Does the target's location in the panoramic view make sense given the query conditions?

3. **Step 3: Context & Attribute Matching**
   - Verify reference objects and visual attributes

### Confidence Score Scale (Float 0.0-5.0)

| Score | Meaning |
|-------|---------|
| 0.0 | Target not visible in Image 1 |
| 0.1-1.9 | Target visible but context missing / location doesn't match conditions |
| 2.0-2.9 | Target visible but spatial relationship wrong |
| 3.0-3.9 | Partial match / some ambiguity |
| 4.0-4.9 | High match - target visible with correct spatial context |
| 5.0 | Perfect match - all conditions satisfied |

### Output Format
Return JSON:
```json
{"is_present": true/false, "score": 0.0-5.0}
```

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks. Start with `{` and end with `}`.
"""


# ============================================================================
# ============================================================================

VLM_SELECT_WITH_PANO_PROMPT = """
You are an expert at selecting the optimal view from multiple candidate frames.

## Input Images
You will receive **N+1 images**:
1. **Image 1, Image 2, ... Image N**: Individual camera frames (the candidate frames)
2. **Image N+1 (Last Image)**: A panoramic view with **numbered labels (1, 2, 3, ...)** showing the spatial location of each candidate frame in the scene

## Understanding the Panoramic View
- The panoramic view shows the **entire scene** from a bird's eye or similar perspective
- **Numbered labels (1, 2, 3, ...)**: Each number corresponds to one of the candidate frames
  - Label "1" = Image 1's location in the scene
  - Label "2" = Image 2's location in the scene
  - etc.
- Use this spatial overview to understand **which camera position is best for viewing the target**

## Selection Criteria (Priority Order)

### 1. Target Visibility (CRITICAL)
- Is the target object clearly visible and unobstructed in the frame?
- Is it well-centered and prominent?

### 2. Spatial Context (HIGH Priority in Panoramic Mode)
- Look at the **panoramic view** - where is the candidate frame located in the scene?
- Does this location make sense for the query's spatial conditions?
- A frame positioned correctly relative to reference objects is better

### 3. Attribute Clarity
- Are visual attributes (color, shape) clearly visible?

## Output Format
Return JSON:
```json
{"selected_index": 0-based-int, "reason": "brief explanation"}
```

- selected_index = 0 means Image 1, 1 means Image 2, etc.

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""


# ============================================================================
# ============================================================================

@dataclass
class ScoredFrame:
    frame_id: str
    rgb_path: str
    score: float
    confidence: float = 0.0


@dataclass
class QueryResult:
    query_idx: int
    scene_id: str
    original_query: str
    target_class: str
    object_id: str
    matched_frame: Optional[ScoredFrame] = None
    unmatched_frames: List[ScoredFrame] = field(default_factory=list)
    status: str = "pending"
    error_message: Optional[str] = None
    scoring_log: List[Dict] = field(default_factory=list)
    best_pano_view: Optional[str] = None
    use_pano_enhance: bool = False


# ============================================================================
# ============================================================================

def _encode_image_to_base64(image_path: str) -> str:
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


# ============================================================================
# ============================================================================

def _call_dashscope_api(
    messages: List[Dict],
    response_format: Dict = None,
    max_tokens: int = 200,
    temperature: float = 0.1
) -> str:
    client = get_openai_client()

    extra_body = {"enable_thinking": False}

    call_kwargs = {
        "model": _DASHSCOPE_API_CONFIG["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": extra_body,
    }

    if response_format:
        call_kwargs["response_format"] = response_format

    for attempt in range(3):
        try:
            completion = client.chat.completions.create(**call_kwargs)
            response = completion.choices[0].message.content
            return response
        except Exception as e:
            logger.warning(f"[API Call] Error: {e}, retry {attempt + 1}/3")
            if attempt == 2:
                raise

    return ""


def vlm_select_best_pano_view(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    use_api: bool = None
) -> Tuple[Optional[str], str]:
    """Select the panorama view that best supports the query."""
    if use_api is None:
        use_api = not _LOCAL_VLM_CONFIG["use_local_vlm"]

    if use_api:
        return _vlm_select_best_pano_view_api(pano_views, query, parsed_query)
    else:
        return _vlm_select_best_pano_view_local(pano_views, query, parsed_query)


def _vlm_select_best_pano_view_api(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3
) -> Tuple[Optional[str], str]:
    import io

    text_prompt = VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()
    text_prompt += f"\n\n**Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += "Please examine all 5 views and select the best one."

    content = [{"type": "text", "text": text_prompt}]

    for view_name in VIEW_ORDER:
        if view_name in pano_views:
            img_byte_arr = io.BytesIO()
            pano_views[view_name].save(img_byte_arr, format='PNG')
            img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_base64}"}
            })
            content.append({"type": "text", "text": f"[{view_name.capitalize()} View]"})

    messages = [
        {"role": "system", "content": "You are an expert at selecting the best viewing angle."},
        {"role": "user", "content": content}
    ]

    try:
        response = _call_dashscope_api(
            messages,
            response_format={"type": "json_object"},
            max_tokens=150,
            temperature=0.1
        )
        return _parse_pano_view_response(response)
    except Exception as e:
        logger.warning(f"[VLM Select Pano API] Error: {e}")
    return None, "API_CALL_FAILED"


def _parse_pano_view_response(response: str) -> Tuple[Optional[str], str]:
    try:
        response = response.strip()
        if response.startswith('```'):
            response = response.split('```')[1]
            if response.startswith('json'):
                response = response[4:]
        data = json.loads(response)
        view = data.get("selected_view", "").lower()
        if view in VIEW_ORDER:
            return view, data.get("reason", "")
        return None, f"Invalid view: {view}"
    except Exception as e:
        return None, f"Parse error: {e}"


def _vlm_select_best_pano_view_local(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3
) -> Tuple[Optional[str], str]:
    global _vlm_pipeline

    if _vlm_pipeline is None:
        model_path = _LOCAL_VLM_CONFIG["model_path"] or _resolve_qwen_model_path()
        load_local_vlm(
            model_path=model_path,
            device=_LOCAL_VLM_CONFIG["device"],
            load_in_4bit=_LOCAL_VLM_CONFIG["load_in_4bit"],
            load_in_8bit=_LOCAL_VLM_CONFIG["load_in_8bit"],
        )

    model = _vlm_pipeline["model"]
    processor = _vlm_pipeline["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return None, "MISSING_QWEN_UTILS"

    text_prompt = VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()
    text_prompt += f"\n\n**Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += "Please examine all 5 views and select the best one."

    temp_dir = os.path.join(PANO_OUTPUT_ROOT, "temp_views")
    os.makedirs(temp_dir, exist_ok=True)

    content_list = [{"type": "text", "text": text_prompt}]

    for view_name in VIEW_ORDER:
        if view_name in pano_views:
            temp_path = os.path.join(temp_dir, f"view_{view_name}.png")
            pano_views[view_name].save(temp_path)
            content_list.append({"type": "image", "image": temp_path})
            content_list.append({"type": "text", "text": f"[{view_name.capitalize()} View]"})

    if len(content_list) == 1:
        return None, "NO_VIEWS_AVAILABLE"

    messages = [
        {
            "role": "user",
            "content": content_list,
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                temperature=0.1,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()
            return _parse_pano_view_response(response)
        except Exception as e:
            logger.warning(f"[VLM Select Pano Local] Error: {e}, retry {attempt + 1}/{max_retries}")
    return None, "MAX_RETRIES_EXCEEDED"


# ============================================================================
# ============================================================================

def build_parsed_query(query_info: Dict) -> Dict:
    parsed_query = {
        "target_class": "",
        "attributes": [],
        "conditions": [],
        "scene_feature": ""
    }

    if "step1_parsing" in query_info:
        step1_parsing = query_info["step1_parsing"]
        if "target_class" in step1_parsing:
            parsed_query["target_class"] = step1_parsing["target_class"]
        if "attributes" in step1_parsing:
            attrs = step1_parsing["attributes"]
            if isinstance(attrs, list):
                parsed_query["attributes"] = attrs
            elif isinstance(attrs, str) and attrs:
                parsed_query["attributes"] = [attrs]
        if "conditions" in step1_parsing:
            conds = step1_parsing["conditions"]
            if isinstance(conds, list):
                parsed_query["conditions"] = conds
            elif isinstance(conds, str) and conds:
                parsed_query["conditions"] = [conds]
        if "scene_feature" in step1_parsing:
            parsed_query["scene_feature"] = step1_parsing["scene_feature"]

    if not parsed_query["target_class"]:
        parsed_query["target_class"] = query_info.get("target_class", "")

    if not parsed_query["attributes"]:
        attrs = query_info.get("attributes", [])
        if isinstance(attrs, list):
            parsed_query["attributes"] = attrs
        elif isinstance(attrs, str) and attrs:
            parsed_query["attributes"] = [attrs]

    if not parsed_query["conditions"]:
        conds = query_info.get("conditions", [])
        if isinstance(conds, list):
            parsed_query["conditions"] = conds
        elif isinstance(conds, str) and conds:
            parsed_query["conditions"] = [conds]

    if not parsed_query["scene_feature"]:
        parsed_query["scene_feature"] = query_info.get("scene_feature", "")

    return parsed_query


def build_score_prompt(original_query: str, parsed_query: Dict) -> str:
    prompt = VLM_SCORE_SYSTEM_PROMPT.strip()
    prompt += f"\n\n**Raw Query**: {original_query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    prompt += f"**Parsed Query**:\n{parsed_json}"
    return prompt


# ============================================================================
# ============================================================================

def _resolve_qwen_model_path() -> str:
    possible_base_paths = [
        _LOCAL_VLM_CONFIG["model_path"],
        _QWEN_MODEL_ID,
    ]
    for base in possible_base_paths:
        if os.path.exists(base):
            snapshots_dir = os.path.join(base, "snapshots")
            if os.path.exists(snapshots_dir):
                for snapshot in os.listdir(snapshots_dir):
                    snapshot_path = os.path.join(snapshots_dir, snapshot)
                    if os.path.isdir(snapshot_path):
                        if os.path.exists(os.path.join(snapshot_path, "config.json")):
                            logger.info(f"[Local VLM] Found model at: {snapshot_path}")
                            return snapshot_path
                if os.path.exists(os.path.join(snapshots_dir, "config.json")):
                    return snapshots_dir
            if os.path.exists(os.path.join(base, "config.json")):
                logger.info(f"[Local VLM] Found model at: {base}")
                return base
    logger.warning(f"[Local VLM] No local model found, will use HuggingFace ID: {_QWEN_MODEL_ID}")
    return _QWEN_MODEL_ID


def load_local_vlm(
    model_path: str = None,
    device: str = "cuda",
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
):
    global _vlm_pipeline
    if _vlm_pipeline is not None:
        return _vlm_pipeline

    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        import torch
    except ImportError as e:
        logger.error(f"Missing required libraries: {e}")
        raise ImportError(f"Missing required libraries: {e}")

    if model_path is None:
        model_path = _LOCAL_VLM_CONFIG["model_path"]

    logger.info(f"Loading local VLM model: {model_path}")

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    elif load_in_8bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto",
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **model_kwargs)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    _vlm_pipeline = {
        "model": model,
        "processor": processor,
        "device": model.device if hasattr(model, 'device') else device,
    }
    logger.info("local VLM Model loaded！")
    return _vlm_pipeline


# ============================================================================
# ============================================================================

def _parse_json_score_response(response: str) -> Tuple[float, str]:
    import re

    logger.debug(f"[DEBUG] Raw VLM response: {response[:500]}...")

    cleaned_response = response.strip()
    if cleaned_response.startswith("```"):
        lines = cleaned_response.split('\n')
        cleaned_lines = []
        skip_first = True
        for line in lines:
            if skip_first and line.startswith("```"):
                skip_first = False
                continue
            if line.strip().startswith("```"):
                continue
            cleaned_lines.append(line)
        cleaned_response = '\n'.join(cleaned_lines).strip()

    try:
        result = json.loads(cleaned_response)
        if isinstance(result, dict):
            score = float(result.get("score", 0.0))
            is_present = result.get("is_present", score > 0.0)
            reason = result.get("reason", f"is_present={is_present}")
            logger.debug(f"[DEBUG] Parsed JSON: score={score}, is_present={is_present}")
            return score, reason
    except json.JSONDecodeError as e:
        logger.warning(f"[DEBUG] JSON parse failed: {e}, trying regex...")

    score = 0.0
    score_pattern = r'"score"\s*:\s*([\d.]+)'
    match = re.search(score_pattern, cleaned_response, re.IGNORECASE)
    if match:
        score = float(match.group(1))
    else:
        score_pattern = r'[Ss]core[:\s]*([\d.]+)'
        match = re.search(score_pattern, cleaned_response)
        if match:
            score = float(match.group(1))

    is_present = True
    if '"is_present"' in cleaned_response or '"is_present":' in cleaned_response:
        is_present_pattern = r'"is_present"\s*:\s*(true|false)'
        match = re.search(is_present_pattern, cleaned_response, re.IGNORECASE)
        if match:
            is_present = match.group(1).lower() == 'true'

    score = max(0.0, min(5.0, score))
    if not is_present:
        score = 0.0

    reason = f"is_present={is_present}, parsed_from_text"
    logger.debug(f"[DEBUG] Regex parsed: score={score}, is_present={is_present}")
    return score, reason


def vlm_score_api(
    image_path: str,
    query: str,
    parsed_query: Dict,
    max_retries: int = 3,
    pano_img_path: str = None
) -> Tuple[float, str]:
    if pano_img_path and os.path.exists(pano_img_path):
        prompt = VLM_SCORE_WITH_PANO_PROMPT.strip()
        parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
        prompt += f"\n\n**Parsed Query**:\n{parsed_json}"
    else:
        prompt = build_score_prompt(query, parsed_query)

    if pano_img_path and os.path.exists(pano_img_path):
        logger.debug(f"[VLM Score API] Enhanced mode with panorama")
        pano_base64 = _encode_image_to_base64(pano_img_path)
        messages = [
            {"role": "system", "content": "You are an expert visual filtering assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_to_base64(image_path)}"}},
                {"type": "text", "text": "\n[Image 2] Panoramic view with green overlay (green area = location of Image 1):"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pano_base64}"}},
                {"type": "text", "text": prompt}
            ]}
        ]
    else:
        image_base64 = _encode_image_to_base64(image_path)
        messages = [
            {"role": "system", "content": "You are an expert visual filtering assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                {"type": "text", "text": prompt}
            ]}
        ]

    try:
        response = _call_dashscope_api(
            messages,
            max_tokens=200,
            temperature=0.1
        )
        score, reason = _parse_json_score_response(response)
        return score, reason
    except Exception as e:
        logger.warning(f"[VLM Score API] Error: {e}")
    return 0.0, "API_CALL_FAILED"


def vlm_score(
    image_path: str,
    query: str,
    parsed_query: Dict,
    use_api: bool = None,
    pano_img_path: str = None
) -> Tuple[float, str]:
    if use_api is None:
        use_api = not _LOCAL_VLM_CONFIG["use_local_vlm"]

    if use_api:
        return vlm_score_api(image_path, query, parsed_query, pano_img_path=pano_img_path)
    else:
        return vlm_score_local(image_path, query, parsed_query, pano_img_path=pano_img_path)


def vlm_select_best_frame(
    image_paths: List[str],
    query: str,
    parsed_query: Dict,
    use_api: bool = None,
    pano_img_path: str = None
) -> Tuple[Optional[int], str]:
    """Select a reference frame from the retrieved candidates."""
    if use_api is None:
        use_api = not _LOCAL_VLM_CONFIG["use_local_vlm"]

    if use_api:
        return vlm_select_best_frame_api(image_paths, query, parsed_query, pano_img_path=pano_img_path)
    else:
        return vlm_select_best_frame_local(image_paths, query, parsed_query, pano_img_path=pano_img_path)


# ============================================================================
# ============================================================================

def vlm_select_best_frame_api(
    image_paths: List[str],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3,
    pano_img_path: str = None
) -> Tuple[Optional[int], str]:
    content = []

    if pano_img_path and os.path.exists(pano_img_path):
        text_prompt = VLM_SELECT_WITH_PANO_PROMPT.strip()
    else:
        text_prompt = VLM_SELECT_BEST_FRAME_PROMPT.strip()

    text_prompt += f"\n\n**Raw Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += f"**Total Candidates**: {len(image_paths)} images\n\n"
    text_prompt += "Please examine all images carefully and select the best one."

    for i, path in enumerate(image_paths):
        image_base64 = _encode_image_to_base64(path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
        })

    if pano_img_path and os.path.exists(pano_img_path):
        pano_base64 = _encode_image_to_base64(pano_img_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{pano_base64}"}
        })
        content.append({"type": "text", "text": "\n[Last Image] Panoramic view with numbered labels (1, 2, 3...) showing each frame's location in the scene."})

    content.append({"type": "text", "text": text_prompt})

    messages = [
        {"role": "system", "content": "You are an expert at selecting optimal views."},
        {"role": "user", "content": content}
    ]

    try:
        response = _call_dashscope_api(
            messages,
            max_tokens=150,
            temperature=0.1
        )
        return _parse_select_response(response, len(image_paths))
    except Exception as e:
        logger.warning(f"[VLM Select API] Error: {e}")
    return None, "API_CALL_FAILED"


def vlm_score_local(
    image_path: str,
    query: str,
    parsed_query: Dict,
    max_retries: int = 3,
    pano_img_path: str = None
) -> Tuple[float, str]:
    global _vlm_pipeline

    if _vlm_pipeline is None:
        model_path = _LOCAL_VLM_CONFIG["model_path"] or _resolve_qwen_model_path()
        load_local_vlm(
            model_path=model_path,
            device=_LOCAL_VLM_CONFIG["device"],
            load_in_4bit=_LOCAL_VLM_CONFIG["load_in_4bit"],
            load_in_8bit=_LOCAL_VLM_CONFIG["load_in_8bit"],
        )

    model = _vlm_pipeline["model"]
    processor = _vlm_pipeline["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return 0.0, "MISSING_QWEN_UTILS"

    if pano_img_path and os.path.exists(pano_img_path):
        prompt = VLM_SCORE_WITH_PANO_PROMPT.strip()
        parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
        prompt += f"\n\n**Parsed Query**:\n{parsed_json}"
    else:
        prompt = build_score_prompt(query, parsed_query)

    if pano_img_path and os.path.exists(pano_img_path):
        logger.debug(f"[VLM Score Local] Enhanced mode with panorama")
        temp_pano_path = os.path.join(PANO_OUTPUT_ROOT, f"temp_pano_{os.getpid()}.jpg")
        os.makedirs(os.path.dirname(temp_pano_path), exist_ok=True)
        with Image.open(pano_img_path) as img:
            img.save(temp_pano_path, quality=95)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": "\n[Image 2] Panoramic view with green overlay (green area = location of Image 1):"},
                    {"type": "image", "image": temp_pano_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False,
                temperature=0.1,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            score, reason = _parse_json_score_response(response)
            return score, reason

        except Exception as e:
            logger.warning(f"[VLM Score Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return 0.0, "MAX_RETRIES_EXCEEDED"


def vlm_select_best_frame_local(
    image_paths: List[str],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3,
    pano_img_path: str = None
) -> Tuple[Optional[int], str]:
    global _vlm_pipeline

    if _vlm_pipeline is None:
        model_path = _LOCAL_VLM_CONFIG["model_path"] or _resolve_qwen_model_path()
        load_local_vlm(
            model_path=model_path,
            device=_LOCAL_VLM_CONFIG["device"],
            load_in_4bit=_LOCAL_VLM_CONFIG["load_in_4bit"],
            load_in_8bit=_LOCAL_VLM_CONFIG["load_in_8bit"],
        )

    model = _vlm_pipeline["model"]
    processor = _vlm_pipeline["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return None, "MISSING_QWEN_UTILS"

    if pano_img_path and os.path.exists(pano_img_path):
        text_prompt = VLM_SELECT_WITH_PANO_PROMPT.strip()
    else:
        text_prompt = VLM_SELECT_BEST_FRAME_PROMPT.strip()

    text_prompt += f"\n\n**Raw Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += f"**Total Candidates**: {len(image_paths)} images\n\n"
    text_prompt += "Please examine all images carefully and select the best one."

    if pano_img_path and os.path.exists(pano_img_path):
        temp_pano_path = os.path.join(PANO_OUTPUT_ROOT, f"temp_pano_select_{os.getpid()}.jpg")
        os.makedirs(os.path.dirname(temp_pano_path), exist_ok=True)
        with Image.open(pano_img_path) as img:
            img.save(temp_pano_path, quality=95)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": path}
                    for path in image_paths
                ] + [
                    {"type": "image", "image": temp_pano_path},
                    {"type": "text", "text": "\n[Last Image] Panoramic view with numbered labels (1, 2, 3...) showing each frame's location."},
                    {"type": "text", "text": text_prompt}
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": path}
                    for path in image_paths
                ] + [{"type": "text", "text": text_prompt}],
            }
        ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                temperature=0.1,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            return _parse_select_response(response, len(image_paths))

        except Exception as e:
            logger.warning(f"[VLM Select Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return None, "MAX_RETRIES_EXCEEDED"


def _parse_select_response(response: str, num_candidates: int) -> Tuple[Optional[int], str]:
    try:
        response_clean = response.strip()
        if response_clean.startswith("```"):
            lines = response_clean.split("\n")
            response_clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        data = json.loads(response_clean)
        selected_index = data.get("selected_index", -1)
        reason = data.get("reason", "")

        if isinstance(selected_index, int) and 0 <= selected_index < num_candidates:
            return selected_index, reason
        else:
            logger.warning(f"[Parse] Invalid index {selected_index}, expected 0-{num_candidates - 1}")
            return None, f"INVALID_INDEX: {selected_index}"

    except json.JSONDecodeError as e:
        logger.warning(f"[Parse] JSON decode error: {e}")
        import re
        match = re.search(r'"selected_index"\s*:\s*(\d+)', response)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < num_candidates:
                return idx, "Parsed from text"
        return None, f"JSON_PARSE_ERROR: {e}"
    except Exception as e:
        return None, f"PARSE_ERROR: {e}"


# ============================================================================
# ============================================================================

def load_input_data() -> Tuple[List[Dict], List[Dict]]:
    logger.info("Loading input data...")

    with open(BATCH_VERIFICATION_PATH, 'r', encoding='utf-8') as f:
        batch_data = json.load(f)
    batch_results = batch_data.get("results", [])
    logger.info(f"  - batch_verification: {len(batch_results)} queries")

    with open(STEP1_PARSED_RESULTS_PATH, 'r', encoding='utf-8') as f:
        step1_results = json.load(f)
    logger.info(f"  - step1_parsed_results: {len(step1_results)} queries")

    return step1_results, batch_results


def get_query_info(query_idx: int, batch_results: List[Dict]) -> Optional[Dict]:
    for item in batch_results:
        if item.get("query_idx") == query_idx:
            return item
    return None


def get_step1_info(query_idx: int, step1_results: List[Dict]) -> Optional[Dict]:
    for item in step1_results:
        if item.get("query_idx") == query_idx:
            return item
    return None


def process_single_query(
    query_idx: int,
    step1_results: List[Dict],
    batch_results: List[Dict],
    use_api: bool = False,
    use_pano_enhance: bool = True
) -> QueryResult:
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing Query {query_idx}")

    query_info_batch = get_query_info(query_idx, batch_results)
    if not query_info_batch:
        logger.error(f"  Missing batch results for query {query_idx}")
        return QueryResult(
            query_idx=query_idx,
            scene_id="unknown",
            original_query="",
            target_class="",
            object_id="",
            status="error",
            error_message="Batch query info not found"
        )

    query_info_step1 = get_step1_info(query_idx, step1_results)
    if not query_info_step1:
        logger.error(f"  Missing parsed input for query {query_idx}")
        return QueryResult(
            query_idx=query_idx,
            scene_id="unknown",
            original_query="",
            target_class="",
            object_id="",
            status="error",
            error_message="Step1 query info not found"
        )

    scene_id = query_info_batch.get("scene_id", "unknown")
    object_id = query_info_batch.get("object_id", query_info_step1.get("object_id", "0"))
    original_query = query_info_step1.get("original_query", "")
    target_class = query_info_step1.get("target_class", "unknown")

    query_info_combined = {
        **query_info_step1,
        "scene_id": scene_id,
        "object_id": object_id,
        "verified_frames": query_info_batch.get("verified_frames", [])
    }

    parsed_query = build_parsed_query(query_info_combined)
    logger.info(f"  Parsed Query: {json.dumps(parsed_query, ensure_ascii=False)[:200]}...")
    logger.info(f"  Scene: {scene_id}")
    logger.info(f"  Target class: {target_class}")
    logger.info(f"  Query: {original_query[:80]}...")

    result = QueryResult(
        query_idx=query_idx,
        scene_id=scene_id,
        original_query=original_query,
        target_class=target_class,
        object_id=object_id
    )

    verified_frames = query_info_batch.get("verified_frames", [])
    logger.info(f"  Frames after CLIP filtering: {len(verified_frames)}")

    if not verified_frames:
        logger.warning("  No verified frames, skipping query")
        result.status = "no_frames"
        return result

    sample_path = verified_frames[0].get("rgb_path", "")
    if sample_path and not os.path.exists(sample_path):
        logger.warning(f"  Image not found: {sample_path}")

    # =========================================================================
    # =========================================================================
    best_pano_view = None

    if use_pano_enhance:
        logger.info(f"\n[Panorama augmentation] Initializing...")
        pano_views = load_panoramic_views(scene_id)
        if pano_views:
            logger.info(f"  Loaded {len(pano_views)} panoramas")
            best_view, view_reason = vlm_select_best_pano_view(
                pano_views, original_query, parsed_query, use_api=use_api
            )
            if best_view and best_view in pano_views:
                best_pano_view = best_view
                logger.info(f"  Best panorama view: {best_pano_view} - {view_reason[:80]}")
            else:
                logger.warning(f"  Panorama selection failed: {best_view}, falling back to frame-only mode")
        else:
            logger.warning(f"  Could not load panorama, falling back to frame-only mode")

    query_dir = os.path.join(OUTPUT_ROOT, f"query_{query_idx:04d}_{scene_id}")
    matched_dir = os.path.join(query_dir, "matched_frames")
    unmatched_dir = os.path.join(query_dir, "unmatched_frames")
    os.makedirs(matched_dir, exist_ok=True)
    os.makedirs(unmatched_dir, exist_ok=True)

    # =========================================================================
    # =========================================================================
    frame_pano_cache = {}  # {frame_id: temp_path}

    if use_pano_enhance and best_pano_view:
        logger.info(f"\n[Panorama augmentation] Generating masked panorama...")
        device = 'cuda' if not use_api else 'cpu'

        for frame in verified_frames:
            frame_id = frame.get("frame_id", "")
            rgb_path = frame.get("rgb_path", "")

            try:
                masked_img, _ = project_single_frame_mask(
                    scene_id=scene_id,
                    rgb_path=rgb_path,
                    best_view=best_pano_view,
                    device=device,
                    downsample=4
                )

                if masked_img:
                    if query_idx == 1:
                        pano_save_dir = os.path.join(PANO_OUTPUT_ROOT, f"query_{query_idx:04d}_{scene_id}")
                        os.makedirs(pano_save_dir, exist_ok=True)
                        pano_save_path = os.path.join(pano_save_dir, f"frame_{frame_id}_pano_projection.jpg")
                        masked_img.save(pano_save_path, quality=95)
                        logger.info(f"  Saving: {pano_save_path}")

                    temp_pano_path = os.path.join(PANO_OUTPUT_ROOT, f"temp_frame_{frame_id}.jpg")
                    os.makedirs(os.path.dirname(temp_pano_path), exist_ok=True)
                    masked_img.save(temp_pano_path, quality=95)
                    frame_pano_cache[frame_id] = temp_pano_path

            except Exception as e:
                logger.warning(f"  Generating frame {frame_id} mask failed: {e}")

        logger.info(f"  Generated {len(frame_pano_cache)} masked panoramas")

        if query_idx == 1 and best_pano_view in pano_views:
            pano_save_dir = os.path.join(PANO_OUTPUT_ROOT, f"query_{query_idx:04d}_{scene_id}")
            os.makedirs(pano_save_dir, exist_ok=True)
            best_pano_path = os.path.join(pano_save_dir, "best_pano_view.jpg")
            pano_views[best_pano_view].save(best_pano_path, quality=95)
            logger.info(f"  Saving best panorama: {best_pano_path}")

    # =========================================================================
    # =========================================================================
    all_scored_frames: List[ScoredFrame] = []

    for frame in verified_frames:
        _check_interrupt()

        frame_id = frame.get("frame_id", "")
        rgb_path = frame.get("rgb_path", "")
        confidence = frame.get("confidence", 0.0)

        logger.info(f"  Scoring frame {frame_id} (conf={confidence:.4f})")

        pano_img_path = frame_pano_cache.get(frame_id) if use_pano_enhance else None

        score, reason = vlm_score(
            rgb_path, original_query, parsed_query,
            use_api=use_api,
            pano_img_path=pano_img_path
        )
        logger.info(f"    Score: {score:.1f} - {reason[:50]}...")

        scored_frame = ScoredFrame(
            frame_id=frame_id,
            rgb_path=rgb_path,
            score=score,
            confidence=confidence
        )
        all_scored_frames.append(scored_frame)
        result.scoring_log.append({
            "frame_id": frame_id,
            "confidence": confidence,
            "score": score,
            "reason": reason
        })

        if _check_stop():
            logger.info("  Interrupt received, Stopping before next frame...")
            raise KeyboardInterrupt(f"Query {query_idx} Processing interrupted")

    all_scored_frames.sort(key=lambda x: x.score, reverse=True)

    # =========================================================================
    # =========================================================================
    if all_scored_frames:
        unique_scores = sorted(set(f.score for f in all_scored_frames), reverse=True)
        top_three_scores = unique_scores[:3]

        top_candidates = [
            f for f in all_scored_frames
            if f.score in top_three_scores and f.score >= 3.0
        ]
        num_candidates = len(top_candidates)

        logger.info(f"  Scoring complete: All score ranges={unique_scores[:5]}..., top3 Score range={top_three_scores}, Candidate frames(>=3.0)={num_candidates}")

        # =========================================================================
        # =========================================================================
        multi_frame_pano_path = None
        if use_pano_enhance and best_pano_view and num_candidates > 1:
            if query_idx == 1:
                logger.info(f"  [Panorama augmentation] Generating multi-frame ID annotated panorama...")
                try:
                    candidates_data = [
                        {'frame_id': f.frame_id, 'rgb_path': f.rgb_path}
                        for f in top_candidates
                    ]

                    id_pano_img = project_multi_frames_ids(
                        scene_id=scene_id,
                        frames_data=candidates_data,
                        best_view=best_pano_view,
                        device='cuda' if not use_api else 'cpu',
                        downsample=4
                    )

                    if id_pano_img:
                        pano_save_dir = os.path.join(PANO_OUTPUT_ROOT, f"query_{query_idx:04d}_{scene_id}")
                        os.makedirs(pano_save_dir, exist_ok=True)
                        multi_frame_pano_path = os.path.join(pano_save_dir, "multi_frames_pano_ids.jpg")
                        id_pano_img.save(multi_frame_pano_path, quality=95)
                        logger.info(f"  Saving multi-frame ID annotated panorama: {multi_frame_pano_path}")
                except Exception as e:
                    logger.warning(f"  Generating multi-frame ID panorama annotation failed: {e}")

        if num_candidates == 0:
            logger.info("  None >= 3.0 candidate frames, checking lower scores...")
            low_score_frames = [f for f in all_scored_frames if f.score < 3.0]
            if not low_score_frames:
                best_frame = all_scored_frames[0]
                logger.warning(f"  No candidates, using highest-scoring frame overall {best_frame.frame_id}")
            else:
                top_low_score = max(f.score for f in low_score_frames)
                top_low_candidates = [f for f in low_score_frames if f.score == top_low_score]

                if len(top_low_candidates) == 1:
                    best_frame = top_low_candidates[0]
                    logger.warning(f"  Low-score fallback: Unique top score, using frame {best_frame.frame_id} (score={best_frame.score:.1f})")
                else:
                    logger.warning(f"  Low-score fallback: Tied frames [{len(top_low_candidates)}  ], starting VLM selection...")
                    candidate_paths = [f.rgb_path for f in top_low_candidates]
                    selected_index = None
                    num_low_candidates = len(top_low_candidates)

                    for retry_round in range(5):
                        if selected_index is not None:
                            break

                        idx, reason = vlm_select_best_frame(
                            candidate_paths,
                            original_query,
                            parsed_query,
                            use_api=use_api,
                            pano_img_path=multi_frame_pano_path
                        )

                        if idx is not None and 0 <= idx < num_low_candidates:
                            selected_index = idx
                            logger.info(f"  low-score VLM selection succeeded: Image {idx} ({top_low_candidates[idx].frame_id}), reason: {reason[:80]}...")
                        else:
                            logger.warning(f"  low-score VLM selection error [{retry_round + 1}/5]: idx={idx}, reason={reason}")

                    if selected_index is None:
                        selected_index = 0
                        logger.warning(f"  low-score VLM all selections failed, using fallback")

                    best_frame = top_low_candidates[selected_index]
        elif num_candidates == 1:
            best_frame = top_candidates[0]
            logger.info(f"  Single candidate selected: {best_frame.frame_id}")
        else:
            logger.info(f"  Multiple candidates [{num_candidates}  ], starting VLM best frame selection...")
            candidate_paths = [f.rgb_path for f in top_candidates]
            selected_index = None
            selection_reason = ""

            for retry_round in range(5):
                if selected_index is not None:
                    break

                idx, reason = vlm_select_best_frame(
                    candidate_paths,
                    original_query,
                    parsed_query,
                    use_api=use_api,
                    pano_img_path=multi_frame_pano_path
                )

                if idx is not None and 0 <= idx < num_candidates:
                    selected_index = idx
                    selection_reason = reason
                    logger.info(f"  VLM selection succeeded: Image {idx} ({top_candidates[idx].frame_id}), reason: {reason[:80]}...")
                else:
                    logger.warning(f"  VLM selection error [{retry_round + 1}/5]: idx={idx}, reason={reason}")

            if selected_index is None:
                best_candidate = max(top_candidates, key=lambda f: f.score)
                selected_index = top_candidates.index(best_candidate)
                logger.warning(f"  VLM all selections failed, using fallback")

            best_frame = top_candidates[selected_index]

        result.matched_frame = best_frame

        best_filename = f"{best_frame.frame_id}_score_{best_frame.score:.1f}.jpg"
        best_dst = os.path.join(matched_dir, best_filename)
        _copy_image_safe(best_frame.rgb_path, best_dst)
        logger.info(f"  Selected frame: {best_frame.frame_id} (score={best_frame.score:.1f})")
        if best_pano_view:
            logger.info(f"  Selected panorama view: {best_pano_view}")

        for frame in all_scored_frames:
            if frame.frame_id == best_frame.frame_id and frame.score == best_frame.score:
                continue
            unmatched_filename = f"{frame.frame_id}_score_{frame.score:.1f}.jpg"
            unmatched_dst = os.path.join(unmatched_dir, unmatched_filename)
            _copy_image_safe(frame.rgb_path, unmatched_dst)
            result.unmatched_frames.append(frame)

        result.status = "success"
        logger.info(f"  Processing complete: 1 matched frames, {len(result.unmatched_frames)} unmatched frames")

        # =========================================================================
        # =========================================================================
        if use_pano_enhance:
            for temp_path in frame_pano_cache.values():
                try:
                    if os.path.exists(temp_path) and temp_path.startswith('/tmp'):
                        os.remove(temp_path)
                except:
                    pass

    result.best_pano_view = best_pano_view
    result.use_pano_enhance = (best_pano_view is not None)

    return result


def _copy_image_safe(src_path: str, dst_path: str) -> bool:
    try:
        if not os.path.exists(src_path):
            logger.warning(f"  Source file not found: {src_path}")
            return False
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.copy2(src_path, dst_path)
        return True
    except Exception as e:
        logger.warning(f"  Copy failed: {e}")
        return False


# ============================================================================
# ============================================================================

def _signal_handler(signum, frame):
    global _SHOULD_STOP
    _SHOULD_STOP = True
    print("\n[Signal] Ctrl+C Received, Stopping safely...")
    print("[Signal] Waiting for current frame before exiting...")

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def _check_interrupt():
    if _check_stop():
        raise KeyboardInterrupt("Interrupt requested")


# ============================================================================
# ============================================================================

def _scored_frame_from_dict(data: Optional[Dict]) -> Optional[ScoredFrame]:
    if not data:
        return None
    return ScoredFrame(
        frame_id=str(data.get("frame_id", "")),
        rgb_path=data.get("rgb_path", ""),
        score=float(data.get("score", 0.0)),
        confidence=float(data.get("confidence", 0.0)),
    )


def load_existing_results(results_path: str = RESULTS_JSON_PATH) -> List[QueryResult]:
    if not os.path.exists(results_path):
        return []

    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            output_data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Could not read checkpoint {results_path}: {e}") from e

    restored_results = []
    for item in output_data.get("results", []):
        restored_results.append(QueryResult(
            query_idx=int(item["query_idx"]),
            scene_id=item.get("scene_id", "unknown"),
            original_query=item.get("original_query", ""),
            target_class=item.get("target_class", ""),
            object_id=str(item.get("object_id", "")),
            matched_frame=_scored_frame_from_dict(item.get("matched_frame")),
            unmatched_frames=[
                _scored_frame_from_dict(frame)
                for frame in item.get("unmatched_frames", [])
                if frame
            ],
            status=item.get("status", "pending"),
            error_message=item.get("error_message"),
            best_pano_view=item.get("best_pano_view"),
            use_pano_enhance=bool(item.get("use_pano_enhance", False)),
        ))

    return sorted(restored_results, key=lambda r: r.query_idx)


def get_pending_query_indices(
    query_start: int,
    query_end: int,
    completed_query_indices
) -> List[int]:
    """Identify queries that still need processing after a restart."""
    completed = set(completed_query_indices)
    return [
        query_idx
        for query_idx in range(query_start, query_end)
        if query_idx not in completed
    ]


def save_results(all_results: List[QueryResult]):
    sorted_results = sorted(all_results, key=lambda r: r.query_idx)
    output_data = {
        "total_queries": len(sorted_results),
        "success_count": sum(1 for r in sorted_results if r.status == "success"),
        "no_match_count": sum(1 for r in sorted_results if r.status == "no_frames"),
        "error_count": sum(1 for r in sorted_results if r.status == "error"),
        "results": []
    }

    for result in sorted_results:
        matched_info = None
        if result.matched_frame:
            matched_info = {
                "frame_id": result.matched_frame.frame_id,
                "rgb_path": result.matched_frame.rgb_path,
                "score": round(result.matched_frame.score, 1),
                "confidence": result.matched_frame.confidence
            }

        unmatched_list = [
            {
                "frame_id": f.frame_id,
                "rgb_path": f.rgb_path,
                "score": round(f.score, 1),
                "confidence": f.confidence
            }
            for f in result.unmatched_frames
        ]

        output_data["results"].append({
            "query_idx": result.query_idx,
            "scene_id": result.scene_id,
            "original_query": result.original_query,
            "target_class": result.target_class,
            "object_id": result.object_id,
            "matched_frame": matched_info,
            "unmatched_frames": unmatched_list,
            "status": result.status,
            "error_message": result.error_message,
            "best_pano_view": result.best_pano_view,
            "use_pano_enhance": result.use_pano_enhance
        })

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    temp_path = RESULTS_JSON_PATH + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, RESULTS_JSON_PATH)

    logger.info(f"\n Results saved to: {RESULTS_JSON_PATH}")


# ============================================================================
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='VLM frame scoring (supports local VLM and DashScope API)')
    parser.add_argument('--query_start', type=int, default=0, help='Start query_idx')
    parser.add_argument('--query_end', type=int, default=None, help='End query_idx')
    parser.add_argument('--max_queries', type=int, default=None, help='Maximum queries')
    parser.add_argument('--use_api', action='store_true', default=False, help='Use DashScope API VLM (default is local VLM)')
    parser.add_argument('--gpu', type=str, default=None, help='GPU device ID')
    parser.add_argument('--no_pano', action='store_true', default=False, help='Disable panorama augmentation')
    parser.add_argument('--no_resume', action='store_true', default=False,
                        help='Disable resume, start at query_start and overwrite previous results')

    args = parser.parse_args()

    if args.use_api:
        logger.info("Using API VLM: qwen3.6-plus (DashScope)")
        _LOCAL_VLM_CONFIG["use_local_vlm"] = False
        use_vlm_api = True
    else:
        _LOCAL_VLM_CONFIG["use_local_vlm"] = True
        if args.gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
            _LOCAL_VLM_CONFIG["device"] = f"cuda:{args.gpu}" if ":" not in args.gpu else args.gpu
        else:
            _LOCAL_VLM_CONFIG["device"] = "cuda"
        _LOCAL_VLM_CONFIG["model_path"] = _resolve_qwen_model_path()
        logger.info(f"Use local VLM: {_LOCAL_VLM_CONFIG['model_path']}")
        use_vlm_api = False

    step1_results, batch_results = load_input_data()

    total_queries = len(batch_results)
    query_start = args.query_start
    query_end = args.query_end if args.query_end is not None else total_queries

    if args.max_queries:
        query_end = min(query_start + args.max_queries, total_queries)

    logger.info(f"Processing range: query {query_start} ~ {query_end - 1} (total {query_end - query_start}  )")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(PANO_OUTPUT_ROOT, exist_ok=True)

    use_pano_enhance = not args.no_pano
    logger.info(f"Panorama augmentation: {'enabled' if use_pano_enhance else 'disabled'}")

    resume = not args.no_resume
    if resume:
        all_results = load_existing_results()
        completed_query_indices = {result.query_idx for result in all_results}
        pending_query_indices = get_pending_query_indices(
            query_start, query_end, completed_query_indices
        )
        logger.info(
            f"Resume: Restored {len(all_results)} results, "
            f"Skipped in range {query_end - query_start - len(pending_query_indices)} entries, "
            f"Pending {len(pending_query_indices)} entries"
        )
        if pending_query_indices:
            logger.info(f"Resuming at query {pending_query_indices[0]}  ")
    else:
        all_results = []
        pending_query_indices = list(range(query_start, query_end))
        logger.info("Resume disabled, reprocessing selected range")

    try:
        for processed_count, query_idx in enumerate(pending_query_indices, start=1):
            _check_interrupt()
            
            logger.info(f"\n{'='*50}")
            logger.info(f"Starting query {query_idx}")
            logger.info(f"{'='*50}")

            result = process_single_query(
                query_idx=query_idx,
                step1_results=step1_results,
                batch_results=batch_results,
                use_api=use_vlm_api,
                use_pano_enhance=use_pano_enhance
            )
            all_results.append(result)

            save_results(all_results)
            logger.info(f"Progress: {processed_count}/{len(pending_query_indices)}")

            if _check_stop():
                logger.info("Interrupt received, Stopping...")
                break

    except KeyboardInterrupt:
        logger.warning("User interrupt, Exiting safely...")
    finally:
        if all_results:
            save_results(all_results)
            logger.info(f"Saved {len(all_results)} query results")

        success = sum(1 for r in all_results if r.status == "success")
        no_match = sum(1 for r in all_results if r.status == "no_frames")
        errors = sum(1 for r in all_results if r.status == "error")

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {'interrupted' if _check_stop() else 'complete'}！")
        logger.info(f"  Total queries: {len(all_results)}")
        logger.info(f"  Success: {success}")
        logger.info(f"  No frames: {no_match}")
        logger.info(f"  Error: {errors}")
        if _check_stop():
            logger.info(f"  (Processing interrupted by user)")
        logger.info(f"{'='*60}")
        
        global _SHOULD_STOP
        _SHOULD_STOP = False


if __name__ == "__main__":
    main()
