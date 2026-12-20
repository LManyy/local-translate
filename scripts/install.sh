#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HY_HOME="${HY_HOME:-${HOME}/bin/hy}"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"

mkdir -p "${HY_HOME}/bin" "${HY_HOME}/models" "${HY_HOME}/tmp" "${HY_HOME}/web"

install -Dm644 "${PROJECT_DIR}/hy_runtime.py" "${HY_HOME}/hy_runtime.py"
install -Dm755 "${PROJECT_DIR}/hy_gateway.py" "${HY_HOME}/hy-gateway"
install -Dm755 "${PROJECT_DIR}/hy_cli.py" "${HY_HOME}/hy-translate"
install -Dm644 "${PROJECT_DIR}/web/index.html" "${HY_HOME}/web/index.html"
install -Dm644 "${PROJECT_DIR}/systemd/hy-gateway.service" "${SYSTEMD_USER_DIR}/hy-gateway.service"

echo "[INFO] 已安装服务文件与 Web 后台至 ${HY_HOME}:"
echo "  - ${HY_HOME}/hy_runtime.py"
echo "  - ${HY_HOME}/hy-gateway"
echo "  - ${HY_HOME}/hy-translate"
echo "  - ${HY_HOME}/web/index.html"
echo "[INFO] 已安装 systemd --user 单元:"
echo "  - ${SYSTEMD_USER_DIR}/hy-gateway.service"
