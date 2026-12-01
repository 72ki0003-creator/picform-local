#!/bin/bash
# PICFORM: Macの環境調査（何もインストール・変更しません。読み取るだけです）
cd "$(dirname "$0")"
{
echo "== 調査日時 =="; date
echo; echo "== macOS =="; sw_vers
echo; echo "== CPU =="; uname -m; sysctl -n machdep.cpu.brand_string
echo; echo "== メモリ =="; echo "$(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
echo; echo "== ストレージ（ホーム）=="; df -h ~ | tail -1
echo; echo "== Python =="; for p in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do command -v "$p" >/dev/null 2>&1 && echo "$p -> $("$p" --version 2>&1)"; done
ls /opt/homebrew/bin/python3.* /Library/Frameworks/Python.framework/Versions 2>/dev/null
echo; echo "== Homebrew =="; (command -v brew && brew --version | head -1) || echo "なし"
echo; echo "== Xcode Command Line Tools =="; xcode-select -p 2>&1
echo; echo "== Pythonライブラリ（python3）=="
python3 - <<'PY'
import platform, sys
print("python", sys.version.split()[0], platform.machine())
for m in ["torch","torchvision","transformers","fastapi","uvicorn","cv2","PIL","numpy"]:
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(m, "未インストール")
try:
    import torch
    print("MPS built:", torch.backends.mps.is_built(), " MPS available:", torch.backends.mps.is_available())
    print("CUDA available:", torch.cuda.is_available())
except Exception:
    print("PyTorchがないため MPS/CUDA は未確認")
PY
} 2>&1 | tee env_report.txt
echo; echo "結果を env_report.txt に保存しました。Claudeに「調査できた」と伝えてください。"
