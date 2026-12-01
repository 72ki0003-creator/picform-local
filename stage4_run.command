#!/bin/bash
# 第4段階：物体検出モデル（Grounding DINO・Florence-2）を入れて、サンドイッチの写真で試す
cd "$(dirname "$0")"
exec > >(tee stage4_log.txt) 2>&1
echo "== 第4段階：物体検出モデルの導入とテスト =="; date
FREE=$(df -g ~ | tail -1 | awk '{print $4}'); echo "空き容量: ${FREE}GB"
if [ "$FREE" -lt 5 ]; then echo "空き容量が5GBより少ないため中止しました。"; exit 1; fi
source "$HOME/picform-venv/bin/activate"
UV="$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")"
echo "-- ライブラリを追加します"
"$UV" pip install transformers accelerate timm einops huggingface_hub
python -c "import transformers; print('transformers', transformers.__version__)"
echo "-- モデルをダウンロードして試します（初回は合計約1.2GBのダウンロードで数分かかります）"
python test_stage4.py
echo "-- 空き容量"; df -h ~ | tail -1
echo "== 第4段階のテスト終了 =="
echo "このウィンドウは閉じてかまいません。"
