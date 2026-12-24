#!/bin/bash

cd "$HOME/Desktop/BİTİRME PROJESİ/physioload-ai" || exit 1

if [ ! -x ".venv/bin/python" ]; then
    python3 -m venv .venv || exit 1
fi

PY=".venv/bin/python"

if ! "$PY" -c "import streamlit, mediapipe, pandas, numpy, PIL" 2>/dev/null; then
    "$PY" -m pip install -e . -r demo/requirements.txt || exit 1
fi

"$PY" -m streamlit run demo/app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --server.headless false
