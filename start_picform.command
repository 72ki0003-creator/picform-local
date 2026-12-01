#!/bin/bash
# PICFORM を起動する（前に起動したサーバーが残っていたら止めてから起動）
cd "$(dirname "$0")"
OLD=$(lsof -ti tcp:8000 2>/dev/null)
if [ -n "$OLD" ]; then echo "前に起動したサーバーを止めます（PID $OLD）"; kill $OLD; sleep 2; fi
source "$HOME/picform-venv/bin/activate"
python server.py
