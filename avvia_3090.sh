#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$#" == 1 && "$1" == "--verifica" ]]; then
    exec python3.12 -B -m miniple.rtx3090 --verifica
fi
if [[ "$#" != 0 ]]; then
    echo "Uso: bash avvia_3090.sh [--verifica]" >&2
    exit 2
fi
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "Per il training serve Linux x86_64. Per i soli controlli usa --verifica." >&2
    exit 1
fi

if ! command -v tmux >/dev/null || ! command -v git >/dev/null || ! command -v curl >/dev/null; then
    privilegi=()
    if [[ "$EUID" != 0 ]]; then
        privilegi=(sudo)
    fi
    "${privilegi[@]}" apt-get update
    "${privilegi[@]}" apt-get install -y tmux git curl ca-certificates
fi
if [[ -z "${TMUX:-}" && -t 0 ]]; then
    if tmux has-session -t '=miniple3090' 2>/dev/null; then
        exec tmux attach -t '=miniple3090'
    fi
    exec tmux new-session -s miniple3090 -c "$PWD" 'bash avvia_3090.sh'
fi

mkdir -p analisi/rtx3090
exec 9>analisi/rtx3090.lock
flock -n 9 || { echo "Pipeline già in esecuzione."; exit 1; }
exec > >(tee -a analisi/rtx3090/esecuzione.log) 2>&1
trap 'echo "Interruzione alla riga $LINENO. Correggi il problema e rilancia lo stesso comando."' ERR
date -u
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
if [[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" != "NVIDIA GeForce RTX 3090" ]]; then
    echo "Serve una sola NVIDIA GeForce RTX 3090." >&2
    exit 1
fi
df -h .
if ! .venv-3090/bin/python -m pip --version >/dev/null 2>&1; then
    if command -v python3.12 >/dev/null && python3.12 -m venv .venv-3090; then
        echo "Ambiente Python 3.12 pronto."
    else
        # uv può scaricare CPython 3.12 anche su template con una versione diversa.
        if ! command -v uv >/dev/null; then
            python3 -m pip install --target analisi/installer 'uv==0.8.22'
            export PATH="$PWD/analisi/installer/bin:$PATH"
        fi
        uv venv --python 3.12 --seed --allow-existing .venv-3090
    fi
fi
source .venv-3090/bin/activate
export PYTHONNOUSERSITE=1
export NLTK_DATA="$PWD/analisi/nltk_data"
export HF_HOME="$PWD/analisi/huggingface"
export MPLCONFIGDIR="$PWD/analisi/matplotlib"
if [[ ! -f .venv-3090/installazione-ok ]]; then
    python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0'
    python -m pip install -r requirements-3090.txt
    python -m pip install --no-deps \
        'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
    python -m pip check
    python -m nltk.downloader -d "$NLTK_DATA" -e punkt_tab
    touch .venv-3090/installazione-ok
fi
python -m pip freeze > analisi/rtx3090/dipendenze.txt
python -u -m miniple.rtx3090
python -u -m scripts.verifica_risultati --ufficiale --tokenizer analisi/rtx3090/condivisi/tokenizer.json
date -u
