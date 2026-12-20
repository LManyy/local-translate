#!/usr/bin/env python3
"""混元本地翻译运行时管理与并发调度核心模块。

核心能力：
- 单实例多槽位并发（llama-server Continuous Batching，-np N），禁止同时加载多份模型。
- 跨模型互斥切换栅栏：等待当前模型所有在途任务完成后再切换，彻底消除切换竞态。
- 线程安全优先级队列：单条实时请求优先于批量子任务，超限触发 QueueFullError（HTTP 429）。
- 全局单调递增翻译序列号（seq）：每条单条/批量任务入队即分配唯一 seq。
- 后端 HTTP 长连接池复用、崩溃自动恢复、空白/纯符号文本快速短路、闲时自动卸载释放显存。
"""

from __future__ import annotations

import concurrent.futures
import heapq
import http.client
import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_FILES: dict[str, str] = {
    "q4": "HY-MT1.5-1.8B-Q4_K_M.gguf",
    "q8": "HY-MT1.5-1.8B-Q8_0.gguf",
}

# 常用语言别名映射：(中文名, 英文名)
LANG_MAP: dict[str, tuple[str, str]] = {
    "zh": ("中文", "Chinese"),
    "zh-cn": ("中文", "Chinese"),
    "zh-hans": ("中文", "Chinese"),
    "chinese": ("中文", "Chinese"),
    "中文": ("中文", "Chinese"),
    "zh-tw": ("繁体中文", "Traditional Chinese"),
    "zh-hant": ("繁体中文", "Traditional Chinese"),
    "en": ("英语", "English"),
    "english": ("英语", "English"),
    "英语": ("英语", "English"),
    "英文": ("英语", "English"),
    "ja": ("日语", "Japanese"),
    "jp": ("日语", "Japanese"),
    "japanese": ("日语", "Japanese"),
    "日语": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
    "korean": ("韩语", "Korean"),
    "韩语": ("韩语", "Korean"),
    "fr": ("法语", "French"),
    "french": ("法语", "French"),
    "法语": ("法语", "French"),
    "de": ("德语", "German"),
    "german": ("德语", "German"),
    "德语": ("德语", "German"),
    "es": ("西班牙语", "Spanish"),
    "spanish": ("西班牙语", "Spanish"),
    "西班牙语": ("西班牙语", "Spanish"),
    "ru": ("俄语", "Russian"),
    "russian": ("俄语", "Russian"),
    "俄语": ("俄语", "Russian"),
    "pt": ("葡萄牙语", "Portuguese"),
    "portuguese": ("葡萄牙语", "Portuguese"),
    "it": ("意大利语", "Italian"),
    "italian": ("意大利语", "Italian"),
}

class QueueFullError(RuntimeError):
    """翻译等待队列已满。"""


class ServiceShuttingDownError(RuntimeError):
    """翻译服务正在关闭，不再接收新任务。"""


def contains_cjk(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            return True
    return False


def needs_translation(text: str) -> bool:
    """判断文本是否包含可翻译自然语言字符（纯空白/数字/标点直接短路）。"""
    return bool(text and text.strip() and any(ch.isalpha() for ch in text))


def resolve_language(lang: str) -> tuple[str, str]:
    key = lang.strip().lower()
    if key in LANG_MAP:
        return LANG_MAP[key]
    cleaned = lang.strip()
    return (cleaned, cleaned)


def build_translation_prompt(text: str, target_lang: str) -> str:
    zh_name, en_name = resolve_language(target_lang)
    is_zh_involved = (zh_name in ("中文", "繁体中文")) or contains_cjk(text)
    if is_zh_involved:
        return (
            f"将以下文本翻译为{zh_name},注意只需要输出翻译后的结果，不要额外解释：\n"
            f"{text}"
        )
    return (
        f"Translate the following segment into {en_name}, without additional explanation.\n"
        f"{text}"
    )


def split_paragraphs(text: str, max_chars: int = 800) -> list[str]:
    """按换行切分长文本，避免单次上下文过长导致截断或复读。"""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in text.splitlines(keepends=True):
        if current and current_len + len(line) > max_chars:
            chunks.append("".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += len(line)

    if current:
        chunks.append("".join(current))
    return chunks


def read_vram_used_mib() -> float | None:
    """读取 AMD/DRM 显卡当前已用显存（MiB），不可用时返回 None。"""
    for path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            return round(int(path.read_text(encoding="utf-8").strip()) / (1024 * 1024), 1)
        except OSError:
            continue
        except ValueError:
            continue
    return None


class BackendConnectionPool:
    """面向内部 llama-server 的轻量 HTTP 长连接池。"""

    def __init__(self, host: str, port: int, max_size: int = 8) -> None:
        self._host = host
        self._port = port
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=max_size)

    def post_json(self, path: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }

        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._acquire(timeout, force_new=(attempt > 0))
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    detail = raw.decode("utf-8", errors="replace")[:500]
                    self._close_quietly(conn)
                    raise RuntimeError(f"llama-server 返回 HTTP {resp.status}: {detail}")
                data = json.loads(raw.decode("utf-8"))
                self._release(conn)
                return data
            except (http.client.HTTPException, OSError) as exc:
                self._close_quietly(conn)
                last_exc = exc
            except json.JSONDecodeError as exc:
                self._close_quietly(conn)
                raise RuntimeError(f"llama-server 返回无效 JSON: {exc}") from exc
        raise RuntimeError(f"调用 llama-server 通信失败: {last_exc}") from last_exc

    def get_json(self, path: str, timeout: float = 2.0) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200:
                return resp.status, json.loads(raw.decode("utf-8"))
            return resp.status, {}
        finally:
            self._close_quietly(conn)

    def clear(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
                self._close_quietly(conn)
            except queue.Empty:
                break

    def _acquire(self, timeout: float, force_new: bool = False) -> http.client.HTTPConnection:
        if not force_new:
            try:
                conn = self._pool.get_nowait()
                conn.timeout = timeout
                if conn.sock is not None:
                    conn.sock.settimeout(timeout)
                return conn
            except queue.Empty:
                pass
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def _release(self, conn: http.client.HTTPConnection) -> None:
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            self._close_quietly(conn)

    @staticmethod
    def _close_quietly(conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except Exception:
            pass


@dataclass(order=True)
class _TranslationTask:
    priority: int
    seq: int
    model_key: str = field(compare=False)
    text: str = field(compare=False)
    target_lang: str = field(compare=False)
    enqueued_at: float = field(compare=False)
    timeout: float = field(compare=False)
    future: concurrent.futures.Future[dict[str, Any]] = field(compare=False)


class TranslationScheduler:
    """统一管理单实例多槽位 llama-server、优先级队列、递增序列号与闲时卸载。"""

    def __init__(
        self,
        hy_home: Path,
        backend_host: str = "127.0.0.1",
        backend_port: int = 18080,
        default_model: str = "q4",
        idle_timeout: int = 1800,
        slots: int = 4,
        ctx_per_slot: int = 2048,
        cpu_threads: int = 4,
        gpu_layers: int = 99,
        max_queue: int = 256,
        max_batch_size: int = 100,
    ) -> None:
        if default_model not in MODEL_FILES:
            raise ValueError(f"不支持的默认模型: {default_model}")

        self.hy_home = hy_home
        self.llama_server_bin = hy_home / "bin" / "llama-server"
        self.models_dir = hy_home / "models"
        self.tmp_dir = hy_home / "tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.backend_host = backend_host
        self.backend_port = backend_port
        self.default_model = default_model
        self.idle_timeout = max(0, int(idle_timeout))
        self.slots = max(1, min(8, int(slots)))
        self.ctx_per_slot = max(512, int(ctx_per_slot))
        self.cpu_threads = max(1, int(cpu_threads))
        self.gpu_layers = int(gpu_layers)
        self.max_queue = max(1, int(max_queue))
        self.max_batch_size = max(1, int(max_batch_size))

        self._conn_pool = BackendConnectionPool(backend_host, backend_port, max_size=self.slots * 2)

        self._cond = threading.Condition()
        self._queue: list[_TranslationTask] = []
        self._in_flight: int = 0
        self._next_seq: int = 1
        self._shutting_down: bool = False

        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self._current_model: str | None = None
        self._state: str = "unloaded"  # unloaded | loading | ready
        self._backend_gen: int = 0
        self._intentional_stop: bool = False
        self._warmup_epoch: int = 0
        self._last_active: float = 0.0
        self._last_load_ms: float = 0.0

        self._total_completed: int = 0
        self._total_failed: int = 0
        self._pending_load_ms_by_model: dict[str, float] = {}

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.slots,
            thread_name_prefix="hy-worker",
        )
        self._stop_event = threading.Event()
        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="hy-dispatcher", daemon=True)
        self._watchdog = threading.Thread(target=self._idle_watcher, name="hy-watchdog", daemon=True)
        self._dispatcher.start()
        self._watchdog.start()

    def available_models(self) -> dict[str, bool]:
        return {
            key: (self.models_dir / filename).is_file()
            for key, filename in MODEL_FILES.items()
        }

    def _validate_model_key(self, model_key: str | None) -> str:
        target = (model_key or self.default_model).strip().lower()
        if target not in MODEL_FILES:
            raise ValueError(f"不支持的模型标识: {target}，可选值: {', '.join(MODEL_FILES.keys())}")
        model_path = self.models_dir / MODEL_FILES[target]
        if not model_path.is_file():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        if not self.llama_server_bin.is_file():
            raise FileNotFoundError(f"推理引擎不存在: {self.llama_server_bin}")
        return target

    def _alloc_seq_locked(self) -> int:
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def _sync_process_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
            self._current_model = None
            self._state = "unloaded"
            self._conn_pool.clear()
            self._close_log_locked()

    def _close_log_locked(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def _stop_backend_locked(self, intentional: bool = True) -> None:
        if intentional:
            self._intentional_stop = True
        self._conn_pool.clear()
        if self._proc is None:
            self._state = "unloaded"
            self._current_model = None
            self._close_log_locked()
            return

        proc = self._proc
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        print(f"[WARN] llama-server (PID {proc.pid}) 强制终止等待超时", flush=True)
        finally:
            self._proc = None
            self._current_model = None
            self._state = "unloaded"
            self._close_log_locked()

    def _wait_backend_ready(self, proc: subprocess.Popen[bytes], timeout_sec: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_path = self.tmp_dir / "llama-server.log"
                tail = ""
                if log_path.is_file():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                raise RuntimeError(f"llama-server 启动失败（退出码 {proc.returncode}）:\n{tail}")
            try:
                status, data = self._conn_pool.get_json("/health", timeout=1.0)
                if status == 200 and data.get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise TimeoutError(f"等待 llama-server 就绪超时（>{timeout_sec}s）")

    def _ensure_model_loaded_locked(self, target: str) -> float:
        """必须在持有 self._cond 且 self._in_flight == 0（切换时）调用。"""
        self._sync_process_locked()
        if self._state == "ready" and self._current_model == target:
            self._last_active = time.monotonic()
            return 0.0

        if self._proc is not None:
            print(f"[INFO] 安全切换模型: {self._current_model} -> {target}", flush=True)
            self._stop_backend_locked()

        model_path = self.models_dir / MODEL_FILES[target]
        self._state = "loading"
        self._current_model = target
        start = time.monotonic()

        env = os.environ.copy()
        bin_dir = str(self.llama_server_bin.parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        env["TMPDIR"] = str(self.tmp_dir)

        total_ctx = self.ctx_per_slot * self.slots
        cmd = [
            str(self.llama_server_bin),
            "-m",
            str(model_path),
            "--host",
            self.backend_host,
            "--port",
            str(self.backend_port),
            "-ngl",
            str(self.gpu_layers),
            "-c",
            str(total_ctx),
            "-t",
            str(self.cpu_threads),
            "-np",
            str(self.slots),
            "--no-webui",
        ]

        log_path = self.tmp_dir / "llama-server.log"
        log_file = None
        try:
            log_file = open(log_path, "wb")
            print(
                f"[INFO] 正在加载模型 {target} ({model_path.name}, slots={self.slots}, ctx={total_ctx}) ...",
                flush=True,
            )
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except Exception:
            if log_file is not None:
                try:
                    log_file.close()
                except OSError:
                    pass
            self._proc = None
            self._current_model = None
            self._state = "unloaded"
            self._cond.notify_all()
            raise

        self._log_file = log_file
        self._proc = proc
        self._intentional_stop = False

        # 等待就绪期间释放锁，允许 /status 与新任务入队而不被阻塞
        self._cond.release()
        try:
            self._wait_backend_ready(proc)
        except Exception:
            self._cond.acquire()
            if self._proc is proc:
                self._stop_backend_locked(intentional=True)
            self._cond.notify_all()
            raise
        else:
            self._cond.acquire()

        if self._proc is not proc or proc.poll() is not None:
            raise RuntimeError("llama-server 在加载完成后意外退出")

        load_ms = (time.monotonic() - start) * 1000.0
        self._last_load_ms = load_ms
        self._backend_gen += 1
        self._state = "ready"
        self._last_active = time.monotonic()
        self._cond.notify_all()
        print(f"[INFO] 模型 {target} 加载完成，耗时 {load_ms:.1f} ms", flush=True)
        return load_ms

    def _dispatch_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop_event.is_set():
                    self._cond.wait(timeout=1.0)

                if self._stop_event.is_set() and not self._queue:
                    return

                self._sync_process_locked()
                head = self._queue[0]

                # 若正在加载，等待加载状态变更
                if self._state == "loading":
                    self._cond.wait(timeout=0.5)
                    continue

                # 若需要加载或切换模型，必须等待所有在途任务完成（跨模型互斥栅栏）
                if self._state != "ready" or self._current_model != head.model_key:
                    if self._in_flight > 0:
                        self._cond.wait(timeout=0.5)
                        continue
                    target_model = head.model_key
                    try:
                        load_ms = self._ensure_model_loaded_locked(target_model)
                        self._pending_load_ms_by_model[target_model] = load_ms
                    except Exception as exc:
                        # 仅精准移除触发加载的原任务（若仍在队列中），避免空队列 heappop 或误杀插队任务
                        if head in self._queue:
                            self._queue.remove(head)
                            heapq.heapify(self._queue)
                            self._total_failed += 1
                            if not head.future.done():
                                head.future.set_exception(exc)
                        self._cond.notify_all()
                    # 加载期间曾释放锁，必须重新回到循环顶部核验最新队首与模型一致性
                    continue

                # 此时模型已就绪且与队首一致，若槽位已满则等待空槽
                if self._in_flight >= self.slots:
                    self._cond.wait(timeout=0.5)
                    continue

                task = heapq.heappop(self._queue)
                load_ms_attr = self._pending_load_ms_by_model.pop(task.model_key, 0.0)
                task_gen = self._backend_gen
                self._in_flight += 1
                self._last_active = time.monotonic()

            try:
                self._executor.submit(self._run_task, task, load_ms_attr, task_gen)
            except Exception as exc:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    self._total_failed += 1
                    self._cond.notify_all()
                if not task.future.done():
                    task.future.set_exception(exc)

    def _run_task(self, task: _TranslationTask, load_ms: float, task_gen: int) -> None:
        queue_wait_ms = (time.monotonic() - task.enqueued_at) * 1000.0
        try:
            result = self._execute_translation_with_retry(task, queue_wait_ms, load_ms, task_gen)
            with self._cond:
                self._total_completed += 1
                self._last_active = time.monotonic()
            if not task.future.done():
                task.future.set_result(result)
        except Exception as exc:
            with self._cond:
                self._total_failed += 1
                self._last_active = time.monotonic()
            if not task.future.done():
                task.future.set_exception(exc)
        finally:
            with self._cond:
                self._in_flight = max(0, self._in_flight - 1)
                self._last_active = time.monotonic()
                self._cond.notify_all()

    def _execute_translation_with_retry(
        self,
        task: _TranslationTask,
        queue_wait_ms: float,
        load_ms: float,
        task_gen: int,
    ) -> dict[str, Any]:
        for attempt in range(2):
            try:
                return self._execute_translation_once(task, queue_wait_ms, load_ms)
            except Exception:
                # 仅在后端进程非主动意外崩溃退出时尝试自动重启并重试一次
                if attempt == 0:
                    with self._cond:
                        while self._state == "loading" and not self._shutting_down:
                            self._cond.wait(timeout=0.2)
                        if self._shutting_down or self._intentional_stop:
                            raise
                        crashed = self._proc is None or self._proc.poll() is not None
                        if crashed and self._backend_gen == task_gen:
                            print("[WARN] 检测到 llama-server 异常退出，正在自动拉起并重试当前任务", flush=True)
                            self._sync_process_locked()
                            load_ms += self._ensure_model_loaded_locked(task.model_key)
                            task_gen = self._backend_gen
                            continue
                        if self._state == "ready" and self._current_model == task.model_key and self._backend_gen > task_gen:
                            # 另一并发线程已完成崩溃重启恢复，直接重试当前请求
                            task_gen = self._backend_gen
                            continue
                raise
        raise RuntimeError("翻译重试次数已耗尽")

    def _execute_translation_once(
        self,
        task: _TranslationTask,
        queue_wait_ms: float,
        load_ms: float,
    ) -> dict[str, Any]:
        chunks = split_paragraphs(task.text)
        translated_chunks: list[str] = []
        total_tokens = 0
        infer_start = time.monotonic()

        for chunk in chunks:
            if not needs_translation(chunk):
                translated_chunks.append(chunk)
                continue
            prompt = build_translation_prompt(chunk.strip(), task.target_lang)
            max_tokens = min(1536, max(128, int(len(chunk) * 2.2) + 64))
            payload = {
                "model": task.model_key,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "top_p": 0.6,
                "top_k": 20,
                "repeat_penalty": 1.08,
                "max_tokens": max_tokens,
                "stream": False,
            }
            data = self._conn_pool.post_json("/v1/chat/completions", payload, timeout=task.timeout)
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage") or {}
            total_tokens += int(usage.get("completion_tokens", 0))
            translated_chunks.append(content)

        infer_ms = (time.monotonic() - infer_start) * 1000.0
        tps = (total_tokens / (infer_ms / 1000.0)) if infer_ms > 0 and total_tokens > 0 else 0.0
        result_text = "\n".join(translated_chunks) if len(translated_chunks) > 1 else translated_chunks[0]

        return {
            "seq": task.seq,
            "translation": result_text,
            "model": task.model_key,
            "target_lang": task.target_lang,
            "queue_wait_ms": round(queue_wait_ms, 1),
            "load_ms": round(load_ms, 1),
            "infer_ms": round(infer_ms, 1),
            "completion_tokens": total_tokens,
            "tokens_per_sec": round(tps, 1),
            "short_circuited": False,
        }

    def _check_idle_unload_locked(self, now: float | None = None) -> bool:
        """检查是否满足闲时卸载条件；若满足则立即卸载并释放显存。"""
        if self.idle_timeout <= 0:
            return False
        ts = time.monotonic() if now is None else now
        if (
            self._state == "ready"
            and self._in_flight == 0
            and not self._queue
            and self._last_active > 0
            and (ts - self._last_active) >= self.idle_timeout
        ):
            print(
                f"[INFO] 模型 {self._current_model} 空闲超过 {self.idle_timeout}s，自动卸载并释放显存",
                flush=True,
            )
            self._stop_backend_locked()
            self._cond.notify_all()
            return True
        return False

    def _idle_watcher(self) -> None:
        with self._cond:
            while not self._stop_event.is_set():
                self._sync_process_locked()
                self._check_idle_unload_locked()
                if self._stop_event.is_set():
                    return
                if self._state != "ready" or self.idle_timeout <= 0:
                    # 休眠或禁用自动卸载时挂起等待，不进行周期轮询
                    self._cond.wait()
                else:
                    self._cond.wait(timeout=1.0)

    def submit_translate(
        self,
        text: str,
        target_lang: str = "zh",
        model_key: str | None = None,
        priority: int = 0,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        target = self._validate_model_key(model_key)

        if not needs_translation(text):
            with self._cond:
                if self._shutting_down:
                    raise ServiceShuttingDownError("服务正在关闭")
                seq = self._alloc_seq_locked()
                self._total_completed += 1
            return {
                "seq": seq,
                "translation": text,
                "model": target,
                "target_lang": target_lang,
                "queue_wait_ms": 0.0,
                "load_ms": 0.0,
                "infer_ms": 0.0,
                "completion_tokens": 0,
                "tokens_per_sec": 0.0,
                "short_circuited": True,
            }

        fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        with self._cond:
            if self._shutting_down:
                raise ServiceShuttingDownError("服务正在关闭，无法接收新翻译任务")
            if len(self._queue) >= self.max_queue:
                raise QueueFullError(f"翻译等待队列已满（上限 {self.max_queue}）")
            seq = self._alloc_seq_locked()
            task = _TranslationTask(
                priority=priority,
                seq=seq,
                model_key=target,
                text=text,
                target_lang=target_lang,
                enqueued_at=time.monotonic(),
                timeout=timeout,
                future=fut,
            )
            heapq.heappush(self._queue, task)
            self._cond.notify_all()

        return fut.result(timeout=timeout + 60.0)

    def submit_batch(
        self,
        items: list[dict[str, Any]],
        default_target_lang: str = "zh",
        model_key: str | None = None,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        if not isinstance(items, list) or len(items) == 0:
            raise ValueError("items 必须为非空数组")
        if len(items) > self.max_batch_size:
            raise ValueError(f"单次批量条数不能超过 {self.max_batch_size}")

        target = self._validate_model_key(model_key)
        batch_start = time.monotonic()

        normalized: list[tuple[int, str | None, str, str]] = []
        need_gpu_count = 0
        for idx, item in enumerate(items):
            if isinstance(item, str):
                text = item
                item_id = None
                t_lang = default_target_lang
            elif isinstance(item, dict):
                text = str(item.get("text", ""))
                item_id = str(item["id"]) if item.get("id") is not None else None
                t_lang = str(item.get("target_lang") or default_target_lang)
            else:
                raise ValueError(f"第 {idx} 条 item 格式无效")
            normalized.append((idx, item_id, text, t_lang))
            if needs_translation(text):
                need_gpu_count += 1

        pending_entries: list[tuple[int, str | None, int, concurrent.futures.Future[dict[str, Any]] | dict[str, Any]]] = []

        with self._cond:
            if self._shutting_down:
                raise ServiceShuttingDownError("服务正在关闭，无法接收批量翻译任务")
            if len(self._queue) + need_gpu_count > self.max_queue:
                raise QueueFullError(
                    f"队列容量不足（当前排队 {len(self._queue)}，本次需入队 {need_gpu_count}，上限 {self.max_queue}）"
                )

            now = time.monotonic()
            for idx, item_id, text, t_lang in normalized:
                seq = self._alloc_seq_locked()
                if not needs_translation(text):
                    self._total_completed += 1
                    pending_entries.append(
                        (
                            idx,
                            item_id,
                            seq,
                            {
                                "seq": seq,
                                "translation": text,
                                "model": target,
                                "target_lang": t_lang,
                                "queue_wait_ms": 0.0,
                                "load_ms": 0.0,
                                "infer_ms": 0.0,
                                "completion_tokens": 0,
                                "tokens_per_sec": 0.0,
                                "short_circuited": True,
                            },
                        )
                    )
                else:
                    fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
                    task = _TranslationTask(
                        priority=1,
                        seq=seq,
                        model_key=target,
                        text=text,
                        target_lang=t_lang,
                        enqueued_at=now,
                        timeout=min(120.0, timeout),
                        future=fut,
                    )
                    heapq.heappush(self._queue, task)
                    pending_entries.append((idx, item_id, seq, fut))
            self._cond.notify_all()

        results: list[dict[str, Any]] = []
        succeeded = 0
        failed = 0
        deadline = batch_start + timeout

        for idx, item_id, seq, handle in pending_entries:
            if isinstance(handle, dict):
                entry = {"index": idx, "status": "ok", **handle}
                if item_id is not None:
                    entry["id"] = item_id
                results.append(entry)
                succeeded += 1
                continue

            remaining = max(1.0, deadline - time.monotonic())
            try:
                res = handle.result(timeout=remaining)
                entry = {"index": idx, "status": "ok", **res}
                if item_id is not None:
                    entry["id"] = item_id
                results.append(entry)
                succeeded += 1
            except Exception as exc:
                entry = {
                    "index": idx,
                    "seq": seq,
                    "status": "error",
                    "error": str(exc),
                    "model": target,
                }
                if item_id is not None:
                    entry["id"] = item_id
                results.append(entry)
                failed += 1

        total_ms = (time.monotonic() - batch_start) * 1000.0
        return {
            "model": target,
            "total": len(results),
            "succeeded": succeeded,
            "failed": failed,
            "total_ms": round(total_ms, 1),
            "results": results,
        }

    def warmup(self, model_key: str | None = None, wait: bool = False) -> dict[str, Any]:
        target = self._validate_model_key(model_key)

        with self._cond:
            if self._shutting_down:
                raise ServiceShuttingDownError("服务正在关闭")
            self._sync_process_locked()
            if self._state == "ready" and self._current_model == target:
                self._last_active = time.monotonic()
                return {
                    "status": "ready",
                    "model": target,
                    "load_ms": 0.0,
                    "already_loaded": True,
                }
            epoch = self._warmup_epoch

        def _do_warmup() -> tuple[float, bool]:
            with self._cond:
                if self._shutting_down:
                    raise ServiceShuttingDownError("服务正在关闭")
                while (
                    (self._in_flight > 0 and self._current_model != target)
                    or self._state == "loading"
                ) and not self._shutting_down and epoch == self._warmup_epoch:
                    self._cond.wait(timeout=0.5)
                if self._shutting_down:
                    raise ServiceShuttingDownError("服务正在关闭")
                if epoch != self._warmup_epoch:
                    return 0.0, False
                self._sync_process_locked()
                if self._state == "ready" and self._current_model == target:
                    self._last_active = time.monotonic()
                    return 0.0, True
                return self._ensure_model_loaded_locked(target), False

        if wait:
            load_ms, already_loaded = _do_warmup()
            return {
                "status": "ready",
                "model": target,
                "load_ms": round(load_ms, 1),
                "already_loaded": already_loaded,
            }

        def _bg() -> None:
            try:
                _do_warmup()
            except Exception as exc:
                print(f"[ERROR] 异步预热模型 {target} 失败: {exc}", flush=True)

        threading.Thread(target=_bg, name="hy-warmup", daemon=True).start()
        return {"status": "loading", "model": target, "already_loaded": False}

    def unload(self, force: bool = False) -> dict[str, Any]:
        with self._cond:
            self._warmup_epoch += 1
            if not force:
                deadline = time.monotonic() + 30.0
                while (self._in_flight > 0 or self._state == "loading") and time.monotonic() < deadline:
                    self._cond.wait(timeout=0.5)
                if self._in_flight > 0 or self._state == "loading":
                    raise TimeoutError("仍有在途翻译或加载任务未结束，请稍后重试或使用 force=true 强制卸载")
            if self._proc is not None:
                print(f"[INFO] 收到卸载请求 (force={force})，正在卸载模型 {self._current_model}", flush=True)
            self._stop_backend_locked(intentional=True)
            self._cond.notify_all()
        return {"status": "unloaded"}

    def update_config(
        self,
        default_model: str | None = None,
        idle_timeout: int | None = None,
    ) -> dict[str, Any]:
        if default_model is not None:
            dm = default_model.strip().lower()
            if dm not in MODEL_FILES:
                raise ValueError(f"不支持的默认模型: {dm}")
        else:
            dm = None

        if idle_timeout is not None:
            if idle_timeout < 0 or idle_timeout > 86400:
                raise ValueError("idle_timeout_seconds 须在 0~86400 之间")

        with self._cond:
            if dm is not None:
                self.default_model = dm
            if idle_timeout is not None:
                self.idle_timeout = idle_timeout
            self._sync_process_locked()
            self._check_idle_unload_locked()
            self._cond.notify_all()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._cond:
            self._sync_process_locked()
            now = time.monotonic()
            self._check_idle_unload_locked(now)
            idle_sec = (
                round(now - self._last_active, 1)
                if self._last_active > 0 and self._state == "ready" and self._in_flight == 0
                else (0.0 if self._in_flight > 0 else None)
            )
            remaining_sec = (
                max(0.0, round(self.idle_timeout - (now - self._last_active), 1))
                if idle_sec is not None and self.idle_timeout > 0 and self._in_flight == 0
                else None
            )
            return {
                "state": self._state,
                "current_model": self._current_model,
                "default_model": self.default_model,
                "available_models": self.available_models(),
                "slots": self.slots,
                "ctx_per_slot": self.ctx_per_slot,
                "idle_seconds": idle_sec,
                "idle_timeout_seconds": self.idle_timeout,
                "unload_in_seconds": remaining_sec,
                "last_load_ms": round(self._last_load_ms, 1) if self._last_load_ms > 0 else None,
                "queue_depth": len(self._queue),
                "in_flight": self._in_flight,
                "max_queue": self.max_queue,
                "next_seq": self._next_seq,
                "total_completed": self._total_completed,
                "total_failed": self._total_failed,
                "backend_pid": self._proc.pid if self._proc and self._proc.poll() is None else None,
                "vram_used_mib": read_vram_used_mib(),
            }

    def shutdown(self, timeout: float = 15.0) -> None:
        with self._cond:
            self._shutting_down = True
            # 拒绝尚未出队的排队任务
            while self._queue:
                task = heapq.heappop(self._queue)
                if not task.future.done():
                    task.future.set_exception(ServiceShuttingDownError("服务正在关闭"))
            self._stop_event.set()
            self._cond.notify_all()

            deadline = time.monotonic() + timeout
            while self._in_flight > 0 and time.monotonic() < deadline:
                self._cond.wait(timeout=0.2)
            self._stop_backend_locked()

        self._executor.shutdown(wait=False, cancel_futures=True)
