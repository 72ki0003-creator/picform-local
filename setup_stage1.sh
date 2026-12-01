#!/bin/bash
# PICFORM 第1段階：Python 3.12 と FastAPI・PyTorch の準備
# ・Mac に元からある Python 3.9 には手を付けません
# ・PICFORM 専用の環境を ~/picform-venv に作ります（不要になったらこのフォルダを消せば元どおり）
set -e
cd "$(dirname "$0")"
exec > >(tee stage1_log.txt) 2>&1
echo "== 第1段階：PythonとFastAPIの準備 =="; date
FREE=$(df -g ~ | tail -1 | awk '{print $4}')
echo "空き容量: ${FREE}GB"
if [ "$FREE" -lt 4 ]; then echo "空き容量が4GBより少ないため中止しました。空きを増やしてから、もう一度実行してください。"; exit 1; fi
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "-- uv（Pythonの管理ツール）をインストールします"; curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")"
echo "-- Python 3.12 を用意します"; "$UV" python install 3.12
echo "-- 専用の環境 ~/picform-venv を作ります"; "$UV" venv --python 3.12 "$HOME/picform-venv"
source "$HOME/picform-venv/bin/activate"
echo "-- ライブラリをインストールします（数分かかります）"
"$UV" pip install fastapi "uvicorn[standard]" python-multipart pillow numpy opencv-python-headless torch torchvision
echo "-- 動作確認"
python - <<'PY'
import sys, torch, fastapi, cv2, PIL, numpy
print("python", sys.version.split()[0])
print("torch", torch.__version__, "/ torchvision OK" if __import__("torchvision") else "")
print("fastapi", fastapi.__version__, "/ opencv", cv2.__version__, "/ pillow", PIL.__version__, "/ numpy", numpy.__version__)
print("MPS built:", torch.backends.mps.is_built(), " MPS available:", torch.backends.mps.is_available())
x = torch.ones(2, 2); print("CPUでの計算:", "OK" if (x @ x).sum().item() == 8 else "NG")
if torch.backends.mps.is_available():
    y = torch.ones(2, 2, device="mps"); print("MPSでの計算:", "OK" if (y @ y).sum().item() == 8 else "NG")
PY
echo "-- 空き容量（インストール後）"; df -h ~ | tail -1
echo "== 第1段階 完了 =="
