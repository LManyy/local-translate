#!/usr/bin/env python3
"""混元本地翻译 HTTP 网关与 Web 管理后台服务。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hy_runtime import (  # noqa: E402
    MODEL_FILES,
    QueueFullError,
    ServiceShuttingDownError,
    TranslationScheduler,
)

MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB


def is_allowed_origin(origin: str | None) -> bool:
    if not origin:
        return False
    return (
        origin.startswith("http://127.0.0.1")
        or origin.startswith("http://localhost")
        or origin.startswith("http://[::1]")
    )


def parse_bool_field(body: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise ValueError(f"字段 {key} 必须为布尔值")
    return val


def parse_optional_str(body: dict[str, Any], key: str) -> str | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if not isinstance(val, str):
        raise ValueError(f"字段 {key} 必须为字符串")
    return val


def locate_web_index(hy_home: Path) -> Path | None:
    candidates = [
        SCRIPT_DIR / "web" / "index.html",
        hy_home / "web" / "index.html",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def make_handler(scheduler: TranslationScheduler, web_index_path: Path | None) -> type[BaseHTTPRequestHandler]:
    class GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stdout.write(f"[HTTP] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

        def _send_bytes(
            self,
            status_code: int,
            content_type: str | None,
            body: bytes,
            close_conn: bool = False,
        ) -> None:
            if close_conn:
                self.close_connection = True
            try:
                self.send_response(status_code)
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                if status_code != 204:
                    self.send_header("Content-Length", str(len(body)))
                origin = self.headers.get("Origin")
                if is_allowed_origin(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Cache-Control", "no-store")
                if close_conn:
                    self.send_header("Connection", "close")
                self.end_headers()
                if status_code != 204 and body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _send_json(self, status_code: int, payload: dict[str, Any], close_conn: bool = False) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status_code, "application/json; charset=utf-8", body, close_conn=close_conn)

        def _read_json(self) -> dict[str, Any]:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("不支持 Transfer-Encoding，请提供 Content-Length")
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"无效的 Content-Length: {raw_len}") from exc
            if length < 0:
                raise ValueError("Content-Length 不能为负数")
            if length > MAX_BODY_BYTES:
                raise OverflowError(f"请求体过大（上限 {MAX_BODY_BYTES // 1024} KiB）")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("请求体读取不完整")
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("请求体必须为 JSON 对象")
            return data

        def do_OPTIONS(self) -> None:
            self._send_bytes(204, None, b"")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/ui", "/index.html"):
                if web_index_path and web_index_path.is_file():
                    self._send_bytes(200, "text/html; charset=utf-8", web_index_path.read_bytes())
                else:
                    self._send_json(404, {"error": "Web 后台页面未安装 (web/index.html)"})
            elif path == "/health":
                self._send_json(200, {"status": "ok"})
            elif path == "/status":
                self._send_json(200, scheduler.get_status())
            else:
                self._send_json(404, {"error": "Not Found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except OverflowError as exc:
                self._send_json(413, {"error": str(exc)}, close_conn=True)
                return
            except Exception as exc:
                self._send_json(400, {"error": f"无效的 JSON 请求体: {exc}"}, close_conn=True)
                return

            try:
                if path == "/warmup":
                    model = parse_optional_str(body, "model")
                    wait = parse_bool_field(body, "wait", False)
                    res = scheduler.warmup(model_key=model, wait=wait)
                    self._send_json(200 if wait else 202, res)
                elif path == "/unload":
                    force = parse_bool_field(body, "force", False)
                    res = scheduler.unload(force=force)
                    self._send_json(200, res)
                elif path == "/config":
                    dm = parse_optional_str(body, "default_model")
                    timeout_val: int | None = None
                    if "idle_timeout_seconds" in body:
                        raw_t = body["idle_timeout_seconds"]
                        if isinstance(raw_t, bool) or not isinstance(raw_t, int):
                            raise ValueError("idle_timeout_seconds 必须为整数")
                        timeout_val = raw_t
                    res = scheduler.update_config(default_model=dm, idle_timeout=timeout_val)
                    self._send_json(200, res)
                elif path == "/translate":
                    text = body.get("text")
                    if text is None or not isinstance(text, str):
                        raise ValueError("缺少字符串字段 text")
                    target_lang = parse_optional_str(body, "target_lang") or "zh"
                    model = parse_optional_str(body, "model")
                    result = scheduler.submit_translate(
                        text=text,
                        target_lang=target_lang,
                        model_key=model,
                        priority=0,
                    )
                    self._send_json(200, result)
                elif path == "/translate/batch":
                    items = body.get("items")
                    if not isinstance(items, list):
                        raise ValueError("缺少数组字段 items")
                    target_lang = parse_optional_str(body, "target_lang") or "zh"
                    model = parse_optional_str(body, "model")
                    result = scheduler.submit_batch(
                        items=items,
                        default_target_lang=target_lang,
                        model_key=model,
                    )
                    self._send_json(200, result)
                else:
                    self._send_json(404, {"error": "Not Found"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except QueueFullError as exc:
                self._send_json(429, {"error": str(exc)})
            except (FileNotFoundError, ServiceShuttingDownError) as exc:
                self._send_json(503, {"error": str(exc)})
            except TimeoutError as exc:
                self._send_json(504, {"error": str(exc) or "请求处理超时"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return GatewayHandler


def main() -> int:
    default_hy_home = Path(os.environ.get("HY_HOME", Path.home() / "bin" / "hy"))
    parser = argparse.ArgumentParser(description="混元本地翻译 HTTP 网关与 Web 后台服务")
    parser.add_argument("--hy-home", type=Path, default=default_hy_home, help="工具与模型根目录（默认 ~/bin/hy）")
    parser.add_argument("--host", default=os.environ.get("HY_HOST", "127.0.0.1"), help="网关监听地址")
    parser.add_argument("--port", type=int, default=int(os.environ.get("HY_PORT", "8787")), help="网关监听端口")
    parser.add_argument("--backend-port", type=int, default=int(os.environ.get("HY_BACKEND_PORT", "18080")), help="内部 llama-server 端口")
    parser.add_argument("--default-model", choices=list(MODEL_FILES.keys()), default=os.environ.get("HY_DEFAULT_MODEL", "q4"), help="默认模型规格")
    parser.add_argument("--idle-timeout", type=int, default=int(os.environ.get("HY_IDLE_TIMEOUT", "1800")), help="闲时自动卸载秒数（默认 1800，即 30 分钟；0 表示禁用）")
    parser.add_argument("--slots", type=int, default=int(os.environ.get("HY_SLOTS", "4")), help="单实例并行槽位数（默认 4）")
    parser.add_argument("--ctx-per-slot", type=int, default=int(os.environ.get("HY_CTX_PER_SLOT", "2048")), help="单槽位上下文长度（默认 2048）")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("HY_CPU_THREADS", "4")), help="辅助 CPU 线程数")
    parser.add_argument("--max-queue", type=int, default=int(os.environ.get("HY_MAX_QUEUE", "256")), help="等待队列上限")
    parser.add_argument("--max-batch-size", type=int, default=int(os.environ.get("HY_MAX_BATCH_SIZE", "100")), help="单次批量最大条数")
    args = parser.parse_args()

    scheduler = TranslationScheduler(
        hy_home=args.hy_home,
        backend_port=args.backend_port,
        default_model=args.default_model,
        idle_timeout=args.idle_timeout,
        slots=args.slots,
        ctx_per_slot=args.ctx_per_slot,
        cpu_threads=args.threads,
        max_queue=args.max_queue,
        max_batch_size=args.max_batch_size,
    )

    web_index_path = locate_web_index(args.hy_home)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), make_handler(scheduler, web_index_path))

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"[INFO] 收到信号 {signum}，正在优雅关闭网关与推理进程...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    print(
        f"[INFO] 混元翻译网关已启动: http://{args.host}:{args.port} "
        f"(默认模型={args.default_model}, slots={args.slots}, 闲时卸载={args.idle_timeout}s, "
        f"WebUI={'已启用' if web_index_path else '未找到'})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        scheduler.shutdown()
        server.server_close()
        print("[INFO] 服务已安全退出", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
