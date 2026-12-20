# HY-MT1.5-1.8B 本地翻译服务安装与使用文档

本文档记录在 Linux + AMD RX 5600 XT（Vulkan / Mesa RADV）环境下，通过 `systemd --user` 部署混元 `HY-MT1.5-1.8B` 双精度（`Q4_K_M` + `Q8_0`）本地翻译服务的完整流程。

核心特性：
- **用时加载 + 闲时自动卸载**：常驻轻量 HTTP 网关（纯 Python 标准库，待机内存约 **15 MB**，空闲零 GPU 占用）；推理进程 `llama-server` 仅在收到预热或翻译请求时拉起，空闲超时后自动终止并彻底释放显存，让显卡回落待机功耗与风扇停转。
- **单实例多槽位真并发 + 跨模型安全切换**：同一时刻仅运行 1 个模型实例，默认开启 `slots=4`（`-np 4 -c 8192`）实现同模型并行推理；跨模型（`q4` ↔ `q8`）切换通过调度队列栅栏等待在途任务完成后安全切换，无竞态中断。
- **优先级队列与递增序列号（`seq`）**：每条单条或批量翻译入队即分配全局唯一递增整数 `seq`，单条实时请求优先于批量子任务，队列满返回 `HTTP 429`。
- **内置离线 Web 管理后台**：访问 `http://127.0.0.1:8787/` 即可使用并列“英译中 / 中译英”双翻译器、模型切换、预热/卸载、状态监控与快捷键操作。
- **目录整洁**：工具与模型统一放 `~/bin/hy/`，缓存与临时文件限定在 `~/bin/hy/tmp/` 与项目内 `./.tmp/`，不写入 `/tmp/`。

---

## 1. 目录结构

### 项目目录（`/work/Projects/local-translate`）
- `hy_runtime.py`：并发调度队列、单实例多槽位运行时、后端长连接池、崩溃自愈与闲时卸载
- `hy_gateway.py`：HTTP 网关与 Web 后台托管入口
- `hy_cli.py`：终端命令行客户端（支持单条/批量/文件/JSON/JSONL）
- `web/index.html`：离线 HTML 后台（并列英→中、中→英双翻译器 + 模型与状态管理）
- `systemd/hy-gateway.service`：`systemd --user` 用户服务单元模板
- `scripts/download_models.py`：下载 `Q4_K_M` 与 `Q8_0` 模型
- `scripts/install.sh`：一键安装至 `~/bin/hy/` 与 `~/.config/systemd/user/`
- `scripts/verify.py`：端到端并发、批量、跨模型切换、CLI 与 WebUI 自动化验证脚本

### 部署目录（`~/bin/hy/` 与 `~/.config/systemd/user/`）
- `~/bin/hy/bin/`：Vulkan 版 `llama-server`（`b13030`）及动态库
- `~/bin/hy/models/`：`HY-MT1.5-1.8B-Q4_K_M.gguf`（1.13 GB）与 `HY-MT1.5-1.8B-Q8_0.gguf`（1.82 GB）
- `~/bin/hy/tmp/`：下载缓存与 `llama-server.log`
- `~/bin/hy/hy_runtime.py`、`~/bin/hy/hy-gateway`、`~/bin/hy/hy-translate`、`~/bin/hy/web/index.html`
- `~/.config/systemd/user/hy-gateway.service`

---

## 2. 安装与部署步骤

### 2.1 初始化项目虚拟环境与下载工具
```bash
mkdir -p .tmp/pip-cache ~/bin/hy/bin ~/bin/hy/models ~/bin/hy/tmp ~/bin/hy/web
python3 -m venv .venv
TMPDIR="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.tmp/pip-cache" ./.venv/bin/pip install -U huggingface_hub
```

### 2.2 部署 Vulkan 版 `llama-server`
```bash
curl -fL -C - -o ~/bin/hy/tmp/llama-b13030-vulkan.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13030/llama-b13030-bin-ubuntu-vulkan-x64.tar.gz

tar -xzf ~/bin/hy/tmp/llama-b13030-vulkan.tar.gz --strip-components=1 -C ~/bin/hy/bin
rm -f ~/bin/hy/tmp/llama-b13030-vulkan.tar.gz

# 验证 Vulkan GPU 识别
LD_LIBRARY_PATH=~/bin/hy/bin ~/bin/hy/bin/llama-server --list-devices
```

### 2.3 下载 `Q4_K_M` 与 `Q8_0` 模型
```bash
./.venv/bin/python ./scripts/download_models.py
```

### 2.4 安装并启用 `systemd --user` 服务
```bash
bash ./scripts/install.sh
systemctl --user daemon-reload
systemctl --user enable --now hy-gateway.service
systemctl --user status hy-gateway.service
```

常用运维命令：
```bash
# 查看实时日志
journalctl --user -u hy-gateway.service -f

# 重启 / 停止服务
systemctl --user restart hy-gateway.service
systemctl --user stop hy-gateway.service
```

如需在任意终端直接使用 `hy-translate`，可在 `~/.bashrc` 或 `~/.zshrc` 中添加：
```bash
export PATH="$HOME/bin/hy:$PATH"
```

---

## 3. Web 后台使用说明

服务启动后，在浏览器访问：**`http://127.0.0.1:8787/`**

- **顶部管理栏**：一键切换 `Q4_K_M` / `Q8_0`、点击“预热加载”或“立即卸载”、切换明暗主题。
- **实时状态看板**：仅在页面加载、预热、卸载、切换模型、修改卸载时间、翻译完成及倒计时归零时请求 `GET /status` 同步状态，平时由前端本地每秒递减倒计时（`x分x秒`，默认 30 分钟，支持底部按分钟动态调整），零多余轮询请求。
- **并列双翻译器**：左侧 **EN → ZH（英译中）**，右侧 **ZH → EN（中译英）**，各自支持“按行批量”模式、复制译文与清空。
- **键盘快捷键**：
  - `Enter`：在当前聚焦输入框直接触发翻译（兼容中文输入法选字不误触）
  - `Shift + Enter`：换行
  - `Tab`：在“英译中”与“中译英”输入框之间快速切换焦点
  - `Esc`：清空当前聚焦翻译器
  - `Alt + 1` / `Alt + 2`：快速切换 `Q4_K_M` / `Q8_0`
  - `Alt + C`：复制当前聚焦翻译器的译文

---

## 4. 终端命令（`hy-translate`）与 HTTP API

### 4.1 终端命令示例
```bash
# 单条翻译（默认模型 q4，输出纯译文）
~/bin/hy/hy-translate "Local GPU translation is fast and private."

# 指定模型 q8 与目标语言 en，显示序列号与吞吐统计
echo "今天天气不错，适合出门散步。" | ~/bin/hy/hy-translate -m q8 -t en -v

# 输出含 seq 的完整 JSON
~/bin/hy/hy-translate --json -m q4 "Hello world"

# 按行批量翻译（标准输入或文件），每条带唯一递增 seq
printf "Line one.\nLine two.\n" | ~/bin/hy/hy-translate --batch -t zh
~/bin/hy/hy-translate --file ./input.txt --jsonl -m q8 -t zh

# 预热 / 状态（附带 x分x秒 剩余时间） / 卸载
~/bin/hy/hy-translate --warmup -m q4
~/bin/hy/hy-translate --status
~/bin/hy/hy-translate --unload
```

### 4.2 HTTP API 接口

| 接口 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/` 或 `/ui` | `GET` | 离线 Web 管理后台页面 |
| `/health` | `GET` | 健康检查 |
| `/status` | `GET` | 完整状态（模型、显存、队列深度、在途数、`next_seq`、`unload_in_seconds` 剩余秒数） |
| `/warmup` | `POST` | 预热/切换模型：`{"model": "q4", "wait": false}`（已加载同模型返回 `already_loaded: true`） |
| `/unload` | `POST` | 卸载模型释放显存：`{"force": false}` |
| `/config` | `POST` | 动态调整配置：`{"default_model": "q8", "idle_timeout_seconds": 1800}` |
| `/translate` | `POST` | 单条翻译，返回含全局递增 `seq` 与耗时指标 |
| `/translate/batch` | `POST` | 批量翻译，每条返回独立递增 `seq`，单条异常不影响其余条目 |

批量翻译请求与响应示例：
```bash
curl -s http://127.0.0.1:8787/translate/batch \
  -H "Content-Type: application/json" \
  -d '{
    "model": "q8",
    "target_lang": "zh",
    "items": [
      {"id": "row-1", "text": "Hello world"},
      {"id": "row-2", "text": "批量测试", "target_lang": "en"}
    ]
  }'
```

---

## 5. 本机实测结果（RX 5600 XT 6GB + Vulkan RADV）

运行自动化验证脚本：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 ./scripts/verify.py
```

实测指标（`HY_SLOTS=4`，`HY_CTX_PER_SLOT=2048`，桌面显存基线 ~1946 MiB）：
- **常驻网关待机内存**：~15.3 MB（空闲显存增量 `0 MiB`）
- **空白/纯数字短路**：直接返回原文本并分配 `seq`，不唤醒 GPU
- **4 路并发 `q4`（含首次模型加载）**：总墙钟耗时 ~1.98 s，净增显存 ~1.66 GiB，序列号唯一递增
- **跨模型并发切换（`q4` + `q8` 混合提交）**：零报错、无中断，净增显存（`q8`）~2.37 GiB
- **批量接口 `POST /translate/batch`（`q8`，4 条混合）**：并行总耗时 **~552 ms**，逐条返回递增 `seq`
- **卸载后显存回收**：立即回落至桌面基线（~1976 MiB）

---

## 6. 清理下载临时缓存（可选）

```bash
rm -rf ~/bin/hy/tmp/hf-cache ./.tmp/pip-cache
```
