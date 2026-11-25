#!/usr/bin/env bash
# Conda 环境准备与只读导入检查，不连接设备。
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check-only" ) ]]; then
    echo '用法：bash start_env.sh [--check-only]' >&2
    exit 2
fi
if ! command -v conda >/dev/null 2>&1; then
    echo '请先安装 Conda 并在当前终端启用 conda。' >&2
    exit 1
fi
cd -- "$PROJECT_DIR"
if [[ "${1:-}" != "--check-only" ]]; then
    if ! conda list -n Robot_env --json >/dev/null 2>&1; then
        conda env create --file "$PROJECT_DIR/environment.yml"
    else
        conda run --no-capture-output -n Robot_env python -m pip install -r "$PROJECT_DIR/requirements.txt"
    fi
fi
conda run --no-capture-output -n Robot_env python -B "$PROJECT_DIR/scripts/check_environment.py"
echo '环境检查完成。进入环境请执行：conda activate Robot_env'
