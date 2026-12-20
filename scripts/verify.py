#!/usr/bin/env python3
"""端到端功能与并发健壮性验证脚本（默认针对已启动的 systemd --user 网关）。"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def read_vram_used_mib() -> float | None:
    for path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            return round(int(path.read_text(encoding="utf-8").strip()) / (1024 * 1024), 1)
        except Exception:
            continue
    return None


def http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: float = 15.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="混元本地翻译服务端到端验证")
    parser.add_argument("--url", default=os.environ.get("HY_GATEWAY_URL", "http://127.0.0.1:8787"), help="网关地址")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    hy_home = Path(os.environ.get("HY_HOME", Path.home() / "bin" / "hy"))
    cli_bin = hy_home / "hy-translate"

    # 1. 卸载确保干净基线 + 检查 Web 后台页面
    http_json(f"{base_url}/unload", method="POST", payload={"force": False})
    vram_base = read_vram_used_mib()
    st0 = http_json(f"{base_url}/status")
    assert st0["idle_timeout_seconds"] == 1800, f"预期默认卸载时间为 1800s，实际为 {st0['idle_timeout_seconds']}"
    print(f"[TEST 1 初始状态] state={st0['state']} slots={st0['slots']} idle_timeout={st0['idle_timeout_seconds']}s vram={vram_base} MiB")

    code, html = http_text(f"{base_url}/")
    assert code == 200 and "本地翻译控制台" in html and "英 → 中" in html and "中 → 英" in html and "copyLeft" in html, "Web 后台页面内容异常"
    print(f"[TEST 2 Web 后台] HTTP {code}, 页面大小={len(html)} 字节")

    # 2. 纯符号/数字短路测试（不应加载模型，仍分配 seq）
    r_short = http_json(f"{base_url}/translate", method="POST", payload={"text": "12345 - 67890", "target_lang": "zh", "model": "q4"})
    st_short = http_json(f"{base_url}/status")
    assert r_short["short_circuited"] is True and st_short["state"] == "unloaded", "短路逻辑异常"
    print(f"[TEST 3 空白/数字短路] seq=#{r_short['seq']} state={st_short['state']} result={r_short['translation']!r}")

    # 3. 4 路同模型并发翻译（验证多槽位 -np 4 与 seq 递增唯一）
    samples = [
        ("Local GPU translation is fast and private.", "zh"),
        ("On-demand model loading saves idle power.", "zh"),
        ("并发调度队列能够保护跨模型切换不中断请求。", "en"),
        ("批量翻译的每一条结果都会返回独立的递增序列号。", "en"),
    ]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                http_json,
                f"{base_url}/translate",
                "POST",
                {"text": txt, "target_lang": lang, "model": "q4"},
            )
            for txt, lang in samples
        ]
        conc_results = [f.result() for f in futs]
    conc_ms = (time.monotonic() - t0) * 1000.0
    seqs = [r["seq"] for r in conc_results]
    assert len(set(seqs)) == 4, f"并发序列号重复: {seqs}"
    vram_q4 = read_vram_used_mib()
    print(f"[TEST 4 四路并发 q4] seqs={seqs} total_wall={conc_ms:.1f}ms vram={vram_q4} MiB")
    for r in conc_results:
        print(f"  [#{r['seq']}] infer={r['infer_ms']}ms {r['tokens_per_sec']} tok/s -> {r['translation']}")

    # 4. 跨模型并发切换无竞态测试（同时提交 q4 与 q8，严格校验模型归属与唯一 seq）
    mix_specs = [
        ("First request on q4.", "zh", "q4"),
        ("Second request switches to q8.", "zh", "q8"),
        ("Third request also on q8.", "zh", "q8"),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        mix_futs = [
            pool.submit(http_json, f"{base_url}/translate", "POST", {"text": t, "target_lang": lang, "model": m})
            for t, lang, m in mix_specs
        ]
        mix_results = [f.result() for f in mix_futs]
    for (_, _, exp_model), res in zip(mix_specs, mix_results):
        if res.get("model") != exp_model or not res.get("translation"):
            raise AssertionError(f"跨模型并发结果异常: expected={exp_model}, got={res}")
    if len({r["seq"] for r in mix_results}) != 3:
        raise AssertionError(f"跨模型并发 seq 重复: {mix_results}")
    vram_q8 = read_vram_used_mib()
    print(f"[TEST 5 跨模型并发无竞态] seqs={[r['seq'] for r in mix_results]} models={[r['model'] for r in mix_results]} vram={vram_q8} MiB")

    # 5. 批量翻译接口测试（每条独立递增 seq，校验 id/顺序/短路）
    batch_payload = {
        "model": "q8",
        "target_lang": "zh",
        "items": [
            {"id": "a1", "text": "Hello from batch item one."},
            {"id": "a2", "text": "2026-12-06"},
            {"id": "a3", "text": "批量翻译第三条测试", "target_lang": "en"},
            {"id": "a4", "text": "Batch translation preserves order and sequence numbers."},
        ],
    }
    r_batch = http_json(f"{base_url}/translate/batch", method="POST", payload=batch_payload)
    batch_seqs = [item["seq"] for item in r_batch["results"]]
    if r_batch["succeeded"] != 4 or len(r_batch["results"]) != 4 or batch_seqs != sorted(batch_seqs) or len(set(batch_seqs)) != 4:
        raise AssertionError(f"批量接口结果异常: {r_batch}")
    if [item.get("id") for item in r_batch["results"]] != ["a1", "a2", "a3", "a4"]:
        raise AssertionError(f"批量顺序错位: {r_batch['results']}")
    if r_batch["results"][1]["translation"] != "2026-12-06" or r_batch["results"][1]["short_circuited"] is not True:
        raise AssertionError(f"批量数字短路异常: {r_batch['results'][1]}")
    print(f"[TEST 6 批量接口] total={r_batch['total']} succeeded={r_batch['succeeded']} seqs={batch_seqs} total_ms={r_batch['total_ms']}ms")
    for item in r_batch["results"]:
        print(f"  [id={item.get('id')} #{item['seq']}] -> {item['translation']}")

    # 5.5 参数边界错误契约测试（拒绝非布尔字符串）
    try:
        http_json(f"{base_url}/unload", method="POST", payload={"force": "false"})
        raise AssertionError("预期 /unload force='false' 返回 400，但请求成功了")
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise AssertionError(f"预期 HTTP 400，实际 HTTP {exc.code}") from exc
    print("[TEST 6.5 参数契约校验] /unload force='false' 正确返回 HTTP 400")

    # 6. CLI 批量 JSONL 模式测试
    cli_out = subprocess.check_output(
        [str(cli_bin), "--url", base_url, "--batch", "--jsonl", "-m", "q4", "-t", "zh"],
        input="CLI batch line one.\nCLI batch line two.\n",
        text=True,
    )
    cli_lines = [json.loads(line) for line in cli_out.strip().splitlines()]
    assert len(cli_lines) == 2 and all(x["status"] == "ok" and "seq" in x for x in cli_lines)
    print(f"[TEST 7 CLI 批量 JSONL] seqs={[x['seq'] for x in cli_lines]} -> {[x['translation'] for x in cli_lines]}")

    # 6.5 重复预热防重、GET /status 纯秒数校验与 CLI --status 剩余时间（x分x秒）校验
    w_dup = http_json(f"{base_url}/warmup", method="POST", payload={"model": "q4", "wait": True})
    assert w_dup.get("already_loaded") is True and w_dup.get("load_ms") == 0.0, f"重复预热未防重: {w_dup}"
    st_ready = http_json(f"{base_url}/status")
    assert "unload_in_human" not in st_ready and isinstance(st_ready.get("unload_in_seconds"), (int, float)), f"GET /status 字段不符: {st_ready}"

    cli_st = json.loads(
        subprocess.check_output([str(cli_bin), "--url", base_url, "--status"], text=True)
    )
    assert cli_st.get("unload_in_human") and "分" in cli_st["unload_in_human"] and "秒" in cli_st["unload_in_human"], f"CLI --status 剩余时间异常: {cli_st}"
    print(f"[TEST 7.5 防重与 --status 剩余时间] api_sec={st_ready['unload_in_seconds']}s | cli_human={cli_st['unload_in_human']}")

    # 6.6 超时归零瞬间 GET /status 触发卸载验证（杜绝 ready, 0s；finally 确保恢复原超时）
    orig_timeout = st0["idle_timeout_seconds"]
    try:
        http_json(f"{base_url}/config", method="POST", payload={"idle_timeout_seconds": 2})
        time.sleep(2.2)
        st_expired = http_json(f"{base_url}/status")
        if st_expired["state"] != "unloaded" or st_expired["unload_in_seconds"] is not None:
            raise AssertionError(f"超时后未立即卸载: {st_expired}")
        print(f"[TEST 7.6 超时即卸验证] state={st_expired['state']} unload_in_seconds={st_expired['unload_in_seconds']}")
    finally:
        http_json(f"{base_url}/config", method="POST", payload={"idle_timeout_seconds": orig_timeout})

    # 7. 重新预热后再验证主动卸载与显存回落
    http_json(f"{base_url}/warmup", method="POST", payload={"model": "q4", "wait": True})
    http_json(f"{base_url}/unload", method="POST", payload={"force": False})
    st_end = http_json(f"{base_url}/status")
    vram_end = read_vram_used_mib()
    if st_end["state"] != "unloaded":
        raise AssertionError(f"主动卸载后状态异常: {st_end}")
    print(f"[TEST 8 主动卸载验证] state={st_end['state']} total_completed={st_end['total_completed']} next_seq=#{st_end['next_seq']} vram={vram_end} MiB")
    print("[INFO] 全部并发、批量、切换、CLI 与 WebUI 验证通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
