#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    if ! command -v uv >/dev/null; then
        echo '请先安装 uv 或者按照 README 使用 Python 3.12 手动建立虚拟环境。'
        exit 1
    fi
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
fi
exec .venv/bin/python -m minepilot.launch
