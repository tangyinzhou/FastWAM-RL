#!/usr/bin/env python3
import argparse
import base64
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except Exception:
    AutoModelForVision2Seq = None


def _load_vlm_model(model_path: str, torch_dtype: torch.dtype):
    if AutoModelForImageTextToText is not None:
        try:
            return AutoModelForImageTextToText.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
        except Exception:
            pass
    if AutoModelForVision2Seq is not None:
        try:
            return AutoModelForVision2Seq.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
        except Exception:
            pass
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )


def _parse_data_url_image(data_url: str) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("Only data URL image is supported, expected: data:image/...;base64,...")
    if ";base64," not in data_url:
        raise ValueError("Invalid image data URL format.")
    _, b64 = data_url.split(";base64,", 1)
    raw = base64.b64decode(b64)
    img = Image.open(BytesIO(raw))
    return img.convert("RGB")


def _extract_subtask_id(text: str) -> int | None:
    text = str(text).strip()
    if text == "":
        return None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "subtask_id" in payload:
            return int(payload["subtask_id"])
    except Exception:
        pass
    match = re.search(r'"subtask_id"\s*:\s*(-?\d+)', text)
    if match:
        return int(match.group(1))
    match = re.search(r"(-?\d+)", text)
    if match:
        return int(match.group(1))
    return None


@dataclass
class ServerConfig:
    model_path: str
    tokenizer_path: str
    host: str
    port: int
    max_new_tokens: int
    device: str
    dtype: str


class VLMService:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch_dtype = self._resolve_dtype(cfg.dtype)
        self.processor = AutoProcessor.from_pretrained(
            cfg.tokenizer_path,
            trust_remote_code=True,
        )
        self.model = _load_vlm_model(cfg.model_path, torch_dtype=torch_dtype)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = self.processor.tokenizer
        self._fallback_lock = threading.Lock()
        self._cpu_fallback_done = False

    def _resolve_dtype(self, dtype_str: str) -> torch.dtype:
        key = str(dtype_str).lower().strip()
        if key in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if key in {"fp16", "float16", "half"}:
            return torch.float16
        if key in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype_str}")

    def _normalize_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        hf_messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []

        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, str):
                hf_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
                continue
            if not isinstance(content, list):
                raise ValueError("`messages[*].content` must be string or list.")

            hf_content: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type", "")).strip()
                if item_type == "text":
                    hf_content.append({"type": "text", "text": str(item.get("text", ""))})
                    continue
                if item_type in {"image_url", "image"}:
                    image_url = item.get("image_url", {})
                    if isinstance(image_url, dict):
                        url = image_url.get("url", "")
                    else:
                        url = str(image_url)
                    img = _parse_data_url_image(str(url))
                    images.append(img)
                    hf_content.append({"type": "image"})
                    continue
            hf_messages.append({"role": role, "content": hf_content})
        return hf_messages, images

    def _should_fallback_to_cpu(self, exc: RuntimeError) -> bool:
        err = str(exc).upper()
        keywords = (
            "CUDNN_STATUS_NOT_INITIALIZED",
            "CUDA INITIALIZATION",
            "CUDA ERROR",
            "CUBLAS",
            "NVIDIA DRIVER",
            "DEVICE-SIDE ASSERT",
        )
        return any(k in err for k in keywords)

    def _fallback_to_cpu_once(self) -> bool:
        with self._fallback_lock:
            if self._cpu_fallback_done:
                return False
            self._cpu_fallback_done = True
            self.device = torch.device("cpu")
            self.model.to(self.device, dtype=torch.float32)
            self.model.eval()
            print("[WARN] Switched model runtime to CPU after CUDA runtime failure.")
            return True

    def _generate_once(
        self,
        prompt_text: str,
        images: list[Image.Image],
        do_sample: bool,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        model_inputs = self.processor(
            text=[prompt_text],
            images=[images] if len(images) > 0 else None,
            return_tensors="pt",
        )
        model_inputs = {
            k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in model_inputs.items()
        }
        gen_kwargs = dict(
            do_sample=do_sample,
            max_new_tokens=max_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
        gen_out = self.model.generate(
            **model_inputs,
            **gen_kwargs,
        )
        prompt_len = int(model_inputs["input_ids"].shape[1])
        out_ids = gen_out[0, prompt_len:].detach().cpu().tolist()
        out_text = self.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        return out_text, int(prompt_len), int(len(out_ids))

    @torch.inference_mode()
    def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages", [])
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("`messages` is required and must be a non-empty list.")
        temperature = float(payload.get("temperature", 0.0))
        max_tokens = int(payload.get("max_tokens", self.cfg.max_new_tokens))
        response_format = payload.get("response_format", {})

        hf_messages, images = self._normalize_messages(messages)
        prompt_text = self.processor.apply_chat_template(
            hf_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        do_sample = temperature > 1e-6
        try:
            out_text, prompt_tokens, completion_tokens = self._generate_once(
                prompt_text=prompt_text,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RuntimeError as exc:
            if self.device.type == "cuda" and self._should_fallback_to_cpu(exc) and self._fallback_to_cpu_once():
                out_text, prompt_tokens, completion_tokens = self._generate_once(
                    prompt_text=prompt_text,
                    images=images,
                    do_sample=do_sample,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                raise

        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            subtask_id = _extract_subtask_id(out_text)
            if subtask_id is not None:
                out_text = json.dumps({"subtask_id": int(subtask_id)}, ensure_ascii=False)

        created = int(time.time())
        usage = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
        }
        model_name = str(payload.get("model", self.cfg.model_path))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": out_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }


class OpenAICompatHandler(BaseHTTPRequestHandler):
    service: VLMService = None  # type: ignore[assignment]

    def _send_json(self, status: int, payload: dict[str, Any]) -> bool:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            # Client timed out or disconnected before response was written.
            return False

    def do_GET(self) -> None:
        if self.path in {"/health", "/v1/health"}:
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if self.path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.service.cfg.model_path,
                            "object": "model",
                            "owned_by": "local",
                        }
                    ],
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length)
            payload = json.loads(raw.decode("utf-8"))
            response = self.service.chat_completions(payload)
            self._send_json(HTTPStatus.OK, response)
        except Exception as exc:
            sent = self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": {
                        "message": str(exc),
                        "type": exc.__class__.__name__,
                    }
                },
            )
            if not sent:
                return

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenAI-compatible local VLM service.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--tokenizer-path", type=str, default="")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument(
        "--disable-cudnn",
        action="store_true",
        help="Disable cuDNN to avoid CUDNN_STATUS_NOT_INITIALIZED runtime errors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
        print("[INFO] cuDNN is disabled by --disable-cudnn.")

    requested_device = str(args.device).strip().lower()
    requested_dtype = str(args.dtype).strip().lower()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print(
            "[WARN] CUDA is unavailable in current environment "
            "(likely driver/runtime mismatch). Falling back to CPU."
        )
        args.device = "cpu"
        if requested_dtype in {"bf16", "bfloat16", "fp16", "float16", "half"}:
            print("[WARN] Switching dtype to float32 for CPU fallback.")
            args.dtype = "float32"

    tokenizer_path = args.tokenizer_path.strip() if str(args.tokenizer_path).strip() else args.model_path
    cfg = ServerConfig(
        model_path=args.model_path,
        tokenizer_path=tokenizer_path,
        host=args.host,
        port=int(args.port),
        max_new_tokens=int(args.max_new_tokens),
        device=str(args.device),
        dtype=str(args.dtype),
    )
    service = VLMService(cfg)
    OpenAICompatHandler.service = service
    server = ThreadingHTTPServer((cfg.host, cfg.port), OpenAICompatHandler)
    print(f"Serving on http://{cfg.host}:{cfg.port}")
    print(f"Model: {cfg.model_path}")
    print(f"Tokenizer: {cfg.tokenizer_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
