"""Local, streaming web interface for the existing CS336 A1 checkpoints.

No web framework or new model download is required. Run with the existing
CS336 Python environment; serve only the files inside dist/ and known models.
"""

import argparse
import codecs
import hashlib
import json
import math
import mimetypes
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assignment1-basics"))

import torch
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import softmax
from cs336_basics.tokenizer import Tokenizer

DIST = Path(__file__).resolve().parent / "dist"
APP_ID = "cs336-local-studio"
SPECIAL = "<|endoftext|>"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    description: str
    checkpoint: Path
    tokenizer: Path
    steps: int
    prompt_format: str = "prose"
    kind: str = "英文故事续写"
    checkpoint_sha256: str | None = None
    parameters: int = 172352
    context_length: int = 64
    attention_type: str = "standard"


def available_models(root=ROOT):
    assignment = root / "assignment1-basics"
    run = assignment / "runs" / "som-curation-v1"
    specs = [
        ModelSpec(
            "baseline", "A1 · TinyStories", "完整语料训练的英文故事模型",
            run / "models/A_baseline/seed-42/checkpoint.pt", run / "data/A_baseline", 600,
        ),
        ModelSpec(
            "som-balanced", "A1 · SOM 均衡", "使用 SOM 均衡采样语料的实验模型",
            run / "models/C_som_balanced/seed-42/checkpoint.pt", run / "data/C_som_balanced", 600,
        ),
        ModelSpec(
            "cpu-demo", "A1 · 初始 Demo", "最初的小样本训练版本",
            assignment / "runs/cpu-demo-final/model/checkpoint.pt",
            assignment / "runs/cpu-demo-final/data", 300,
        ),
    ]
    fine_tuned = []
    for run_name, model_id, folder, title in (
        ("ai-english-580k-v1", "ai-580k-full", "full", "58万 · AI 短英文问答"),
        ("ai-english-580k-v1", "ai-580k-lora", "lora-r8", "58万 · LoRA"),
        ("ai-english-580k-v1", "ai-580k-rbf", "genlora-r8", "58万 · RBF 小适配器"),
        ("ai-english-580k-v1", "ai-580k-rbf-matched", "genlora-r31", "58万 · RBF 对照"),
        ("ai-english-v2", "ai-full", "full", "AI · 短英文问答"),
        ("ai-english-v2", "ai-lora", "lora-r8", "AI · LoRA"),
        ("ai-english-v2", "ai-rbf", "genlora-r8", "AI · RBF 小适配器"),
        ("ai-english-v2", "ai-rbf-matched", "genlora-r23", "AI · RBF 对照"),
    ):
        directory = root / "fine-tuning-runs" / run_name / folder
        if (directory / "summary.json").is_file() and (directory / "config.json").is_file():
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            tokenizer_directory = (root / "training-runs/expanded-580k-v1/data" if run_name == "ai-english-580k-v1"
                                   else root / "custom-data/ai-english/prepared")
            fine_tuned.append(ModelSpec(
                model_id, title, "使用 AI 短英文问答训练；直接生成当前问题的回答",
                directory / "last-merged.pt", tokenizer_directory, summary["steps"],
                "short_qa_v1", "AI 短英文问答", summary.get("final_checkpoint_sha256"),
                summary["base_parameters"], config["model"]["context_length"],
            ))
    experiment = root / "fine-tuning-runs/rbf-ols-580k-v1"
    if (experiment / "summaries.json").is_file():
        completed = json.loads((experiment / "summaries.json").read_text(encoding="utf-8"))
        for folder, model_id, title, description in (
            ("rbf-adamw", "rbf-fullbatch-control", "58万 · RBF 全量对照", "原始 RBF 初始化，AdamW 全量梯度训练对照"),
            ("ols-adamw", "rbf-ols-adamw", "58万 · OLS + AdamW", "从 LoRA 拟合 RBF 基函数，再用 AdamW 微调的实验版本"),
            ("ols-steepest", "rbf-ols-steepest", "58万 · OLS + 最速下降", "与 OLS + AdamW 相同初始化，使用全量负梯度和回溯搜索"),
        ):
            directory = experiment / folder
            if folder in completed and (directory / "config.json").is_file():
                summary = completed[folder]
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                fine_tuned.append(ModelSpec(
                    model_id, title, description,
                    directory / "last-merged.pt", root / "training-runs/expanded-580k-v1/data", summary["steps"],
                    "short_qa_v1", "RBF 算法实验", summary["final_checkpoint_sha256"],
                    summary["base_parameters"], config["model"]["context_length"],
                ))
    expanded = root / "training-runs/expanded-580k-v1/pretrain"
    if (expanded / "summary.json").is_file():
        summary = json.loads((expanded / "summary.json").read_text(encoding="utf-8"))
        specs.insert(0, ModelSpec(
            "base-580k", "58万 · 基础模型", "英文故事与少量 AI 训练文本的基础训练版本，用于续写对照",
            expanded / "checkpoint.pt", root / "training-runs/expanded-580k-v1/data", summary["best_step"],
            checkpoint_sha256=summary["selected_checkpoint_sha256"],
            parameters=summary["total_parameters"], context_length=summary["context_length"],
        ))
    primary = root / "fine-tuning-runs/ai-short-english-v3"
    if all((primary / name).is_file() for name in ("acceptance.json", "summary.json", "config.json", "checkpoint.pt")):
        acceptance = json.loads((primary / "acceptance.json").read_text(encoding="utf-8"))
        summary = json.loads((primary / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((primary / "config.json").read_text(encoding="utf-8"))
        if (acceptance.get("passed") is True and acceptance.get("review_completed") is True
                and acceptance.get("review_accepted_test_answers", 0) >= 80
                and acceptance.get("test_examples") == 100 and acceptance.get("regression_passes") == 8
                and acceptance.get("selected_checkpoint_sha256") == summary["selected_checkpoint_sha256"]
                and sha256(primary / "checkpoint.pt") == summary["selected_checkpoint_sha256"]):
            fine_tuned.insert(0, ModelSpec(
                "ai-short-english-v3", "58万 · 短英文主模型 v3",
                "通过本轮限定问法验收；面向 AI 基础概念和招呼，直接生成短英文回答",
                primary / "checkpoint.pt", root / "training-runs/expanded-580k-v1/data", summary["best_step"],
                "short_qa_v1", "AI 短英文主模型", summary["selected_checkpoint_sha256"],
                summary["base_parameters"], config["model"]["context_length"],
            ))
    fusion = root / "fine-tuning-runs/ai-fusion-v1"
    if all((fusion / name).is_file() for name in ("acceptance.json", "review.json", "summary.json", "config.json", "checkpoint.pt")):
        acceptance = json.loads((fusion / "acceptance.json").read_text(encoding="utf-8"))
        summary = json.loads((fusion / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((fusion / "config.json").read_text(encoding="utf-8"))
        if (acceptance.get("passed") is True and acceptance.get("review_completed") is True
                and acceptance.get("review_accepted_test_answers", 0) >= 80
                and acceptance.get("test_examples") == 100 and acceptance.get("regression_passes") == 13
                and summary.get("training_finished") is True and summary.get("all_components_contributed") is True
                and acceptance.get("selected_checkpoint_sha256") == summary["selected_checkpoint_sha256"]
                and sha256(fusion / "checkpoint.pt") == summary["selected_checkpoint_sha256"]
                and acceptance.get("review_sha256") == sha256(fusion / "review.json")
                and (primary / "checkpoint.pt").is_file()
                and sha256(primary / "checkpoint.pt") == summary["base_checkpoint_sha256"]):
            position = 1 if fine_tuned and fine_tuned[0].id == "ai-short-english-v3" else 0
            fine_tuned.insert(position, ModelSpec(
                "ai-fusion-v1", "v3 · LoRA/RBF/OLS 融合",
                "LoRA 教师 → OLS 初始化 RBF 低秩适配器 → AdamW → 最速下降；限定短英文实验",
                fusion / "checkpoint.pt", root / "training-runs/expanded-580k-v1/data",
                sum(s["best_step"] for s in summary.get("stages", {}).values()) or summary["best_step"],
                "short_qa_v1", "RBF 融合实验", summary["selected_checkpoint_sha256"],
                summary["base_parameters"], config["model"]["context_length"],
            ))
    specs = fine_tuned + specs
    hopfield = root / "training-runs/hopfield-long-v1/depth-16/hopfield"
    if all((hopfield / name).is_file() for name in ("summary.json", "config.json", "last.pt")):
        summary = json.loads((hopfield / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((hopfield / "config.json").read_text(encoding="utf-8"))
        if summary.get("completed") is True:
            specs.append(ModelSpec(
                "hopfield-16l-3000", "202万 · Hopfield（16层）",
                "16层混合语料基础模型，用于英文故事续写与 AI 文本实验",
                hopfield / "last.pt", root / "training-runs/expanded-580k-v1/data", summary["steps"],
                kind="Hopfield 注意力实验", checkpoint_sha256=summary["final_checkpoint_sha256"],
                parameters=summary["parameters"], context_length=config["model"]["context_length"],
                attention_type="hopfield",
            ))
    return {
        spec.id: spec for spec in specs
        if spec.checkpoint.is_file() and (spec.tokenizer / "vocab.json").is_file()
        and (spec.tokenizer / "merges.json").is_file()
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_number(value, name, low, high, integer=False):
    valid_type = type(value) is int if integer else type(value) in (int, float)
    if not valid_type or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} 必须在 {low} 到 {high} 之间")
    return value


def validate_request(payload, model_ids):
    if not isinstance(payload, dict):
        raise TypeError("请求必须是 JSON 对象")
    model_id = payload.get("model", next(iter(model_ids), ""))
    if not isinstance(model_id, str) or model_id not in model_ids:
        raise ValueError("请选择已存在的本地模型")
    short_qa = getattr(model_ids[model_id], "prompt_format", "prose") == "short_qa_v1"
    messages = payload.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 100:
        raise ValueError("请提供 1 到 100 条会话消息")
    normalized = []
    total = 0
    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("消息格式无效")
        role, content = message.get("role"), message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("消息格式无效")
        total += len(content)
        if total > 32000:
            raise ValueError("会话过长，请新建对话")
        normalized.append({"role": role, "content": content})
    if normalized[-1]["role"] != "user" or not normalized[-1]["content"].strip():
        raise ValueError("请输入简短英文问题或故事开头")
    history = payload.get("use_history", True)
    if type(history) is not bool:
        raise ValueError("use_history 必须是布尔值")
    request_id = payload.get("request_id", secrets.token_hex(16))
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
        raise ValueError("请求编号无效")
    return {
        "model": model_id,
        "messages": normalized,
        "use_history": history,
        "request_id": request_id,
        "max_new_tokens": bounded_number(payload.get("max_new_tokens", 64 if short_qa else 256), "生成上限", 1, 2048, True),
        "temperature": bounded_number(payload.get("temperature", 0.0 if short_qa else 0.85), "随机性", 0, 2),
        "top_p": bounded_number(payload.get("top_p", 0.95), "Top-p", 0.01, 1),
        "seed": bounded_number(payload.get("seed", 43), "随机种子", 0, 2**32 - 1, True),
    }


def make_prompt(messages, use_history, prompt_format="prose"):
    if prompt_format == "short_qa_v1":
        # These models learned single-question examples, with this exact prefix.
        return f"User: {messages[-1]['content'].strip()}\nAssistant:"
    if prompt_format != "prose":
        raise ValueError("Unknown model prompt format")
    # These checkpoints learned story continuation, not User/Assistant tags.
    # Preserve prose directly instead of introducing an untrained chat format.
    if not use_history:
        return messages[-1]["content"].strip()
    parts = []
    for message in messages:
        text = message["content"]
        if not text:
            continue
        if message["role"] == "user" and parts:
            parts.append("\n\n")
        parts.append(text)
    return "".join(parts).strip()


def token_events(model, tokenizer, prompt, options, cancel):
    """Yield actual autoregressive tokens, decoding partial UTF-8 safely."""
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("提示词不能为空")
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(options["seed"])
    eos = tokenizer.byte_to_id[SPECIAL.encode()]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    start = time.perf_counter()
    tokens = 0
    reason = "length"
    yield {"event": "start", "prompt_tokens": len(prompt_ids), "context_length": model.context_length}
    with torch.inference_mode():
        for _ in range(options["max_new_tokens"]):
            if cancel.is_set():
                reason = "cancelled"
                break
            logits = model(ids[:, -model.context_length:])[:, -1, :]
            if options["temperature"] == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                probabilities = softmax(logits / options["temperature"], dim=-1)
                if options["top_p"] < 1:
                    sorted_probs, sorted_ids = probabilities.sort(descending=True, dim=-1)
                    keep = sorted_probs.cumsum(-1) - sorted_probs < options["top_p"]
                    sorted_probs *= keep
                    sorted_probs /= sorted_probs.sum(-1, keepdim=True)
                    sample = torch.multinomial(sorted_probs, 1, generator=rng)
                    next_id = sorted_ids.gather(-1, sample)
                else:
                    next_id = torch.multinomial(probabilities, 1, generator=rng)
            token_id = int(next_id.item())
            if cancel.is_set():
                reason = "cancelled"
                break
            if token_id == eos:
                reason = "eos"
                break
            tokens += 1
            text = decoder.decode(tokenizer.vocab[token_id])
            if text:
                yield {"event": "token", "text": text}
            ids = torch.cat((ids, next_id), dim=-1)
    tail = decoder.decode(b"", final=True)
    if tail:
        yield {"event": "token", "text": tail}
    yield {
        "event": "done", "reason": reason, "tokens": tokens,
        "seconds": round(time.perf_counter() - start, 3),
    }


class Runtime:
    def __init__(self, specs):
        self.specs = specs
        self.cache = {}
        self.inference_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs = {}
        self.instance_id = secrets.token_hex(12)

    def load(self, model_id):
        # Caller holds inference_lock: a single CPU job and cache fill at a time.
        if model_id not in self.cache:
            spec = self.specs[model_id]
            if spec.checkpoint_sha256 and sha256(spec.checkpoint) != spec.checkpoint_sha256:
                raise ValueError("模型文件与训练记录不匹配")
            state = torch.load(spec.checkpoint, map_location="cpu", weights_only=False)
            actual_format = state["config"].get("fine_tuning", {}).get("prompt_format", "prose")
            if actual_format != spec.prompt_format:
                raise ValueError("模型的提问格式与训练配置不匹配")
            for name in ("vocab", "merges"):
                expected = state["config"]["data"].get(f"{name}_sha256")
                if expected and sha256(spec.tokenizer / f"{name}.json") != expected:
                    raise ValueError("模型与分词器不匹配，请检查本地训练文件")
            tokenizer = Tokenizer.from_files(
                spec.tokenizer / "vocab.json", spec.tokenizer / "merges.json", [SPECIAL]
            )
            if len(tokenizer.vocab) != state["config"]["model"]["vocab_size"]:
                raise ValueError("模型词表与分词器不匹配")
            model_config = state["config"]["model"]
            if model_config.get("attention_type", "standard") != spec.attention_type:
                raise ValueError("模型的注意力结构与登记信息不匹配")
            if "attention_type" in model_config:
                from hopfield_experiments.model import HopfieldTransformerLM
                model = HopfieldTransformerLM(**model_config)
            else:
                model = TransformerLM(**model_config)
            model.load_state_dict(state["model"])
            if model.context_length != spec.context_length or sum(p.numel() for p in model.parameters()) != spec.parameters:
                raise ValueError("模型结构与网页中的模型信息不匹配")
            model.eval()
            self.cache[model_id] = model, tokenizer
        return self.cache[model_id]

    def register(self, request_id):
        with self.jobs_lock:
            if request_id in self.jobs:
                raise ValueError("请求编号重复，请重试")
            cancel = threading.Event()
            self.jobs[request_id] = cancel
            return cancel

    def cancel(self, request_id):
        with self.jobs_lock:
            if request_id in self.jobs:
                self.jobs[request_id].set()
                return True
        return False

    def unregister(self, request_id):
        with self.jobs_lock:
            self.jobs.pop(request_id, None)

    def cancel_all(self):
        with self.jobs_lock:
            for cancel in self.jobs.values():
                cancel.set()


class ChatServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, runtime):
        self.runtime = runtime
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CS336Studio/1.0"

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # A closed browser tab or cancelled fetch is a normal disconnect.
            return

    def log_message(self, fmt, *args):
        # Do not log prompts, request bodies or conversations.
        print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}", flush=True)

    def response_headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def respond(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.response_headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def trusted_host(self):
        host = self.headers.get("Host", "")
        return host in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def do_GET(self):
        if not self.trusted_host():
            self.respond({"error": "请使用本机地址访问"}, 403)
            return
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.respond({"app": APP_ID, "status": "ready", "instance_id": self.server.runtime.instance_id})
            return
        if path == "/api/models":
            self.respond({
                "models": [
                    {"id": s.id, "name": s.name, "description": s.description, "steps": s.steps,
                     "device": "CPU", "language": "English", "kind": s.kind, "context_length": s.context_length,
                     "parameters": s.parameters, "prompt_format": s.prompt_format, "attention_type": s.attention_type}
                    for s in self.server.runtime.specs.values()
                ],
                "default_model": next(iter(self.server.runtime.specs), None),
            })
            return
        files = {"/": "index.html", "/index.html": "index.html", "/style.css": "style.css", "/app.js": "app.js", "/logo.svg": "logo.svg"}
        if path not in files or not (DIST / files[path]).is_file():
            self.respond({"error": "页面不存在"}, 404)
            return
        file = DIST / files[path]
        body = file.read_bytes()
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self.response_headers(200, f"{mime}; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_POST(self):
        self.connection.settimeout(20)
        if not self.trusted_host():
            self.respond({"error": "请使用本机地址访问"}, 403)
            return
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://localhost:{self.server.server_port}", f"http://127.0.0.1:{self.server.server_port}"}:
            self.respond({"error": "只接受本机网页请求"}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 256000:
                raise ValueError("请求大小无效")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请使用 JSON 请求")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("请求未完整接收")
            payload = json.loads(body)
            path = urlsplit(self.path).path
            if path == "/api/shutdown":
                instance_id = payload.get("instance_id") if isinstance(payload, dict) else None
                if not isinstance(instance_id, str) or not secrets.compare_digest(
                    instance_id.encode("utf-8"), self.server.runtime.instance_id.encode("ascii")
                ):
                    self.respond({"error": "服务编号不匹配，未关闭任何服务"}, 403)
                    return
                self.server.runtime.cancel_all()
                self.respond({"stopped": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if path == "/api/cancel":
                if not isinstance(payload, dict) or not isinstance(payload.get("request_id"), str):
                    raise ValueError("请求编号无效")
                self.respond({"cancelled": self.server.runtime.cancel(payload["request_id"])})
                return
            if path != "/api/generate":
                self.respond({"error": "接口不存在"}, 404)
                return
            options = validate_request(payload, self.server.runtime.specs)
        except (ValueError, TypeError, UnicodeError) as error:
            self.respond({"error": str(error)}, 400)
            return
        runtime = self.server.runtime
        if not runtime.inference_lock.acquire(blocking=False):
            self.respond({"error": "模型正在生成，请稍后再试"}, 409)
            return
        cancel = None
        stream_started = False
        try:
            cancel = runtime.register(options["request_id"])
            # Close-delimited NDJSON can be read incrementally by browser fetch.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            stream_started = True
            self.event({"event": "loading", "model": options["model"]})
            model, tokenizer = runtime.load(options["model"])
            prompt = make_prompt(options["messages"], options["use_history"], runtime.specs[options["model"]].prompt_format)
            for event in token_events(model, tokenizer, prompt, options, cancel):
                self.event(event)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            if cancel:
                cancel.set()
        except Exception as error:  # noqa: BLE001 -- contain model failures at the HTTP streaming boundary
            print(f"Generation failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            if stream_started:
                try:
                    self.event({"event": "error", "error": "模型加载或生成失败，请查看本地服务日志"})
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
            else:
                self.respond({"error": str(error)}, 400)
        finally:
            if cancel is not None:
                runtime.unregister(options["request_id"])
            runtime.inference_lock.release()

    def event(self, event):
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()


def local_health(port):
    """Check the loopback service directly, without proxy or external requests."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
            health = json.loads(response.read(4096))
        if (
            isinstance(health, dict) and health.get("app") == APP_ID
            and health.get("status") == "ready" and isinstance(health.get("instance_id"), str)
        ):
            return health
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return None


def stop_local_service(port, instance_id):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/shutdown",
        data=json.dumps({"instance_id": instance_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with opener.open(request, timeout=5) as response:
        if json.loads(response.read(4096)).get("stopped") is not True:
            raise ValueError("The local service did not confirm shutdown")


def main():
    parser = argparse.ArgumentParser(description="CS336 Studio local chat interface")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--open-browser", action="store_true", help="Open the local page in your browser")
    parser.add_argument("--stop", action="store_true", help="Ask this local CS336 service to shut down")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535")
    health = local_health(args.port)
    if args.stop:
        if health is None:
            print("No CS336 Studio service is running on this port.", flush=True)
            return
        try:
            stop_local_service(args.port, health["instance_id"])
        except (OSError, ValueError, urllib.error.URLError) as error:
            parser.error(f"Could not stop the local service. Close its console window instead. {error}")
        print("CS336 Studio stopped.", flush=True)
        return
    if health is not None:
        print(f"CS336 Studio is already running: http://localhost:{args.port}", flush=True)
        if args.open_browser:
            webbrowser.open(f"http://localhost:{args.port}")
        return
    torch.set_num_threads(2)
    specs = available_models()
    if not specs:
        parser.error("No trained A1 checkpoints found. Run the existing A1 demo or curation experiment first.")
    try:
        server = ChatServer((args.host, args.port), Runtime(specs))
    except OSError as error:
        parser.error(f"Could not open local port {args.port}; choose another --port if it is busy. {error}")
    print(f"CS336 Studio ready: http://localhost:{args.port}", flush=True)
    print(f"Available models: {', '.join(specs)}", flush=True)
    print("Keep this console window open. Press Ctrl+C or close the window to stop.", flush=True)
    if args.open_browser:
        browser_timer = threading.Timer(0.3, webbrowser.open, args=[f"http://localhost:{args.port}"])
        browser_timer.daemon = True
        browser_timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.runtime.cancel_all()
        server.server_close()


if __name__ == "__main__":
    main()
