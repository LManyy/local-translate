#!/usr/bin/env python3
"""本地混元翻译终端命令行工具（调用本地 HTTP 网关）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def request_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本地翻译网关 ({url}): {exc.reason}") from exc


def main() -> int:
    default_url = os.environ.get("HY_GATEWAY_URL", "http://127.0.0.1:8787").rstrip("/")
    parser = argparse.ArgumentParser(description="混元本地翻译终端客户端")
    parser.add_argument("text", nargs="*", help="待翻译文本（省略时从标准输入读取）")
    parser.add_argument("-t", "--to", dest="target_lang", default="zh", help="目标语言（如 zh/en/ja/ko/fr，默认 zh）")
    parser.add_argument("-m", "--model", choices=["q4", "q8"], default=None, help="指定模型精度（q4 或 q8）")
    parser.add_argument("--url", default=default_url, help="网关地址（默认 http://127.0.0.1:8787）")
    parser.add_argument("--batch", action="store_true", help="批量翻译模式（按行读取标准输入或将多个参数作为多条）")
    parser.add_argument("-f", "--file", type=Path, default=None, help="从文件按行批量翻译")
    parser.add_argument("--json", dest="as_json", action="store_true", help="以完整 JSON 格式输出（含序列号 seq）")
    parser.add_argument("--jsonl", action="store_true", help="批量模式下按行输出 JSONL（每条含 seq）")
    parser.add_argument("--warmup", action="store_true", help="提前预热加载模型")
    parser.add_argument("--wait", action="store_true", help="与 --warmup 配合，等待模型加载完成再返回")
    parser.add_argument("--unload", action="store_true", help="卸载模型并释放显存")
    parser.add_argument("--force", action="store_true", help="与 --unload 配合，强制立即卸载")
    parser.add_argument("--status", action="store_true", help="查看当前网关与队列状态")
    parser.add_argument("-v", "--verbose", action="store_true", help="在标准错误输出序列号、耗时与吞吐统计")
    args = parser.parse_args()

    try:
        if args.status:
            res = request_json(f"{args.url}/status", method="GET", timeout=15.0)
            remaining = res.get("unload_in_seconds")
            if isinstance(remaining, (int, float)):
                total_s = max(0, int(remaining))
                res["unload_in_human"] = f"{total_s // 60}分{total_s % 60}秒"
            else:
                res["unload_in_human"] = None
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.warmup:
            payload: dict[str, Any] = {"wait": args.wait}
            if args.model:
                payload["model"] = args.model
            res = request_json(f"{args.url}/warmup", method="POST", payload=payload, timeout=120.0)
            print(json.dumps(res, ensure_ascii=False))
            return 0

        if args.unload:
            res = request_json(f"{args.url}/unload", method="POST", payload={"force": args.force}, timeout=45.0)
            print(json.dumps(res, ensure_ascii=False))
            return 0

        # 批量模式（--file 或 --batch）
        if args.file is not None or args.batch:
            if args.file is not None:
                if not args.file.is_file():
                    raise FileNotFoundError(f"输入文件不存在: {args.file}")
                lines = args.file.read_text(encoding="utf-8").splitlines()
            elif args.text:
                lines = list(args.text)
            elif not sys.stdin.isatty():
                lines = sys.stdin.read().splitlines()
            else:
                raise ValueError("批量模式需要提供 --file、位置参数或标准输入")

            items = [{"id": str(i + 1), "text": line} for i, line in enumerate(lines)]
            payload = {"items": items, "target_lang": args.target_lang}
            if args.model:
                payload["model"] = args.model

            res = request_json(f"{args.url}/translate/batch", method="POST", payload=payload, timeout=300.0)
            if args.as_json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.jsonl:
                for item in res.get("results", []):
                    print(json.dumps(item, ensure_ascii=False))
            else:
                for item in res.get("results", []):
                    if item.get("status") == "ok":
                        print(f"[#{item.get('seq')}] {item.get('translation', '')}")
                    else:
                        print(f"[#{item.get('seq')} ERROR] {item.get('error', '')}", file=sys.stderr)
            if args.verbose:
                sys.stderr.write(
                    f"[INFO] model={res.get('model')} total={res.get('total')} "
                    f"succeeded={res.get('succeeded')} failed={res.get('failed')} "
                    f"total_ms={res.get('total_ms')}ms\n"
                )
            return 0 if res.get("failed", 0) == 0 else 2

        # 单条模式
        if args.text:
            text = " ".join(args.text)
        elif not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            parser.print_help(sys.stderr)
            return 1

        payload = {"text": text, "target_lang": args.target_lang}
        if args.model:
            payload["model"] = args.model

        res = request_json(f"{args.url}/translate", method="POST", payload=payload, timeout=180.0)
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(res.get("translation", ""))
        if args.verbose:
            sys.stderr.write(
                f"[INFO] seq=#{res.get('seq')} model={res.get('model')} "
                f"queue={res.get('queue_wait_ms')}ms load={res.get('load_ms')}ms "
                f"infer={res.get('infer_ms')}ms tokens={res.get('completion_tokens')} "
                f"speed={res.get('tokens_per_sec')} tok/s\n"
            )
        return 0
    except Exception as exc:
        sys.stderr.write(f"[ERROR] {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
