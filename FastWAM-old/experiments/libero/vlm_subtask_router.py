import base64
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image


@dataclass
class VLMRouterConfig:
    base_url: str
    model_name: str
    api_key: str = ""
    timeout_s: float = 30.0
    temperature: float = 0.0
    max_tokens: int = 128
    max_retries: int = 5
    retry_sleep_s: float = 1.0
    image_max_side: int = 384
    use_response_format: bool = True
    prompt_template: str = (
        "You are a robot subtask selector.\n"
        "Given the current robot observations (multi-camera images), the task instruction, and candidate subtasks,\n"
        "select exactly one candidate subtask id for the NEXT chunk.\n"
        "Return strictly JSON: {\"subtask_id\": <integer>} with no extra text."
    )


def load_task_subtask_candidates(dataset_dir: str) -> dict[str, list[str]]:
    planning_path = Path(dataset_dir) / "meta" / "libero10_planning.jsonl"
    if not planning_path.exists():
        raise FileNotFoundError(f"Missing planning file: {planning_path}")

    task_to_candidates: dict[str, list[str]] = {}
    with planning_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            record = json.loads(line)
            if "task" not in record or "current_subtask" not in record:
                raise KeyError(
                    f"Missing `task` or `current_subtask` at {planning_path}:{line_idx}"
                )
            task = str(record["task"])
            subtask = str(record["current_subtask"])
            bucket = task_to_candidates.setdefault(task, [])
            if subtask not in bucket:
                bucket.append(subtask)
    return task_to_candidates


def encode_image_to_data_url(image_rgb: np.ndarray) -> str:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image [H, W, 3], got shape {tuple(image_rgb.shape)}"
        )
    pil = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def resize_image_keep_aspect(image_rgb: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return image_rgb
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    long_side = max(h, w)
    if long_side <= max_side:
        return image_rgb
    scale = float(max_side) / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    pil = pil.resize((new_w, new_h), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def _extract_json_dict(text: str) -> dict[str, Any]:
    text = str(text).strip()
    if text == "":
        raise ValueError("Empty VLM response text.")
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except Exception:
        pass

    left = text.find("{")
    right = text.rfind("}")
    if left >= 0 and right > left:
        candidate = text[left : right + 1]
        payload = json.loads(candidate)
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Failed to parse JSON object from response: {text}")


def _extract_subtask_id_fallback(text: str) -> int | None:
    text = str(text).strip()
    if text == "":
        return None
    match = re.search(r'"subtask_id"\s*:\s*(-?\d+)', text)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(-?\d+)\b", text)
    if match:
        return int(match.group(1))
    return None


class VLMSubtaskRouter:
    def __init__(self, cfg: VLMRouterConfig):
        self.cfg = cfg
        self._chat_url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        self.last_debug: dict[str, Any] = {}

    def _build_user_text(
        self,
        task: str,
        candidates: list[str],
        temporal_context: Optional[dict[str, Any]] = None,
    ) -> str:
        options = "\n".join([f"{idx}: {name}" for idx, name in enumerate(candidates)])
        temporal_text = ""
        if temporal_context is not None:
            obs_frame_idx = int(temporal_context.get("obs_frame_idx", -1))
            history_frame_indices = list(temporal_context.get("history_frame_indices", []))
            history_stride = int(temporal_context.get("history_stride", 32))
            temporal_text = (
                "Temporal observation context:\n"
                f"- Current observation frame index (0-based): {obs_frame_idx}\n"
                f"- History anchor frames sampled every {history_stride} frames before current: {history_frame_indices}\n"
                "- Image blocks are provided in temporal order (old -> new).\n"
                "- Subtasks are sequential and order-sensitive; choose the most plausible next subtask according to progress.\n\n"
            )
        return (
            f"{self.cfg.prompt_template}\n\n"
            f"{temporal_text}"
            f"Task:\n{task}\n\n"
            f"Candidate subtasks (id: text):\n{options}\n\n"
            "Return JSON only."
        )

    def _build_messages(
        self,
        task: str,
        candidates: list[str],
        obs_images: dict[str, np.ndarray],
        temporal_context: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": self._build_user_text(
                    task=task,
                    candidates=candidates,
                    temporal_context=temporal_context,
                ),
            }
        ]
        for image_tag, image in obs_images.items():
            resized = resize_image_keep_aspect(
                image_rgb=image,
                max_side=int(self.cfg.image_max_side),
            )
            data_url = encode_image_to_data_url(resized)
            content.append({"type": "text", "text": f"observation_tag={image_tag}"})
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        return [{"role": "user", "content": content}]

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if str(self.cfg.api_key).strip() != "":
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(
            self._chat_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_s)) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = "<unreadable-http-error-body>"
            raise RuntimeError(
                f"VLM HTTPError: status={exc.code} reason={exc.reason} body={detail}"
            ) from exc
        return json.loads(raw.decode("utf-8"))

    def predict_subtask_id(
        self,
        *,
        task: str,
        candidates: list[str],
        obs_images: dict[str, np.ndarray],
        temporal_context: Optional[dict[str, Any]] = None,
    ) -> tuple[int, str]:
        if len(candidates) == 0:
            raise ValueError("Empty candidate list for VLM routing.")

        messages = self._build_messages(
            task=task,
            candidates=candidates,
            obs_images=obs_images,
            temporal_context=temporal_context,
        )
        question_text = self._build_user_text(
            task=task,
            candidates=candidates,
            temporal_context=temporal_context,
        )
        last_error: Optional[Exception] = None
        for attempt in range(int(self.cfg.max_retries)):
            try:
                payload = {
                    "model": self.cfg.model_name,
                    "messages": messages,
                    "temperature": float(self.cfg.temperature),
                    "max_tokens": int(self.cfg.max_tokens),
                }
                if bool(self.cfg.use_response_format):
                    payload["response_format"] = {"type": "json_object"}
                response = self._post_chat(payload)
                choices = response.get("choices", [])
                if not choices:
                    raise ValueError(f"Invalid VLM response (no choices): {response}")
                message = choices[0].get("message", {})
                content = message.get("content", "")
                parsed: dict[str, Any] = {}
                pred_id: int | None = None
                try:
                    parsed = _extract_json_dict(content)
                    if "subtask_id" in parsed:
                        pred_id = int(parsed["subtask_id"])
                except Exception:
                    pred_id = _extract_subtask_id_fallback(content)
                    if pred_id is not None:
                        parsed = {"subtask_id": int(pred_id)}
                if pred_id is None:
                    raise ValueError(f"`subtask_id` missing or unparsable in response: {content}")
                if pred_id < 0 or pred_id >= len(candidates):
                    raise ValueError(
                        f"Predicted subtask_id out of range: {pred_id}, "
                        f"valid=[0,{len(candidates)-1}]"
                    )
                self.last_debug = {
                    "question_text": question_text,
                    "vlm_raw_content": str(content),
                    "vlm_parsed_json": parsed,
                    "pred_subtask_id": int(pred_id),
                    "pred_subtask": str(candidates[pred_id]),
                    "attempt": int(attempt + 1),
                }
                return pred_id, candidates[pred_id]
            except (
                ValueError,
                KeyError,
                json.JSONDecodeError,
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                RuntimeError,
            ) as exc:
                last_error = exc
                self.last_debug = {
                    "question_text": question_text,
                    "error": str(exc),
                    "attempt": int(attempt + 1),
                }
                logging.warning(
                    "VLM subtask routing failed on attempt %d/%d: %s",
                    attempt + 1,
                    int(self.cfg.max_retries),
                    exc,
                )
                if attempt + 1 < int(self.cfg.max_retries):
                    time.sleep(float(self.cfg.retry_sleep_s))
        raise RuntimeError(
            f"VLM subtask routing failed after {int(self.cfg.max_retries)} attempts."
        ) from last_error
