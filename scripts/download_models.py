#!/usr/bin/env python3
"""从 Hugging Face 下载 HY-MT1.5-1.8B Q4_K_M 与 Q8_0 模型至指定目录。"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "tencent/HY-MT1.5-1.8B-GGUF"
MODELS = {
    "q4": "HY-MT1.5-1.8B-Q4_K_M.gguf",
    "q8": "HY-MT1.5-1.8B-Q8_0.gguf",
}


def main() -> int:
    default_hy_home = Path(os.environ.get("HY_HOME", Path.home() / "bin" / "hy"))
    parser = argparse.ArgumentParser(description="下载 HY-MT1.5-1.8B GGUF 模型")
    parser.add_argument(
        "--hy-home",
        type=Path,
        default=default_hy_home,
        help="模型与工具根目录（默认 ~/bin/hy）",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=["q4", "q8"],
        help="要下载的模型规格（默认同时下载 q4 与 q8）",
    )
    args = parser.parse_args()

    models_dir = args.hy_home / "models"
    cache_dir = args.hy_home / "tmp" / "hf-cache"
    models_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TMPDIR"] = str(args.hy_home / "tmp")

    for key in args.models:
        filename = MODELS[key]
        print(f"[INFO] 开始下载模型 {key} ({filename}) -> {models_dir}", flush=True)
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=str(models_dir),
            cache_dir=str(cache_dir),
        )
        size_mb = Path(path).stat().st_size / (1024 * 1024)
        print(f"[INFO] 下载完成: {path} ({size_mb:.1f} MB)", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
