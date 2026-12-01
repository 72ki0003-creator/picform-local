#!/bin/bash
# 第6段階：名前の直しと 自然物／人工物／未判定 の分類を、サンドイッチとケーキの写真で試す
cd "$(dirname "$0")"
exec > >(tee stage6_log.txt) 2>&1
echo "== 第6段階：名前の直しと 自然物／人工物／未判定 の分類のテスト =="; date
FREE=$(df -g ~ | tail -1 | awk '{print $4}'); echo "空き容量: ${FREE}GB"
if [ "$FREE" -lt 4 ]; then echo "空き容量が4GBより少ないため中止しました。"; exit 1; fi
source "$HOME/picform-venv/bin/activate"
python -c "import transformers; print('transformers', transformers.__version__)"
[ -f test_images/cake.jpg ] || cp "$(ls -t results/*/input.jpg | head -1)" test_images/cake.jpg 2>/dev/null; echo "テスト画像: $(ls test_images/*.jpg | xargs -n1 basename | tr "\n" " ")"

echo; echo "-- テスト1：プログラムから直接（初回は分類モデル CLIP 約0.6GB をダウンロードします）"
python test_stage6.py || echo "!! テスト1でエラーが出ました"

echo; echo "-- テスト2：サーバー経由（ブラウザと同じ道筋）"
OLD=$(lsof -ti tcp:8000 2>/dev/null)
if [ -n "$OLD" ]; then echo "前に起動したサーバーが動いていたので止めます（PID $OLD）"; kill $OLD; sleep 2; fi
python server.py --no-browser > stage6_server_log.txt 2>&1 &
SP=$!
for i in $(seq 1 150); do
  R=$(curl -s http://127.0.0.1:8000/health | python -c "import sys,json; print(json.load(sys.stdin)['ready'])" 2>/dev/null)
  [ "$R" = "True" ] && break; sleep 2
done
echo "サーバーのモデル準備: $R"
rm -f /tmp/picform_s5_id; curl -s -F "file=@test_images/sandwich.jpg" http://127.0.0.1:8000/analyze > /tmp/picform_s5.json
python - <<'PY'
import json
j = json.load(open("/tmp/picform_s5.json"))
if "objects" not in j or "timing" not in j:
    print("解析エラー:", j); raise SystemExit
print("ID", j["id"], " 物体", len(j["objects"]), "個 ", j["counts"], j["timing"])
for o in j["objects"]:
    print(f"  #{o['id']:>2} {o['category_ja']:<4} {o['label']:<22} ({o['name_ja']})  {o['mask_url']}")
open("/tmp/picform_s5_id", "w").write(j["id"])
PY
ID=$(cat /tmp/picform_s5_id 2>/dev/null)
echo "/mask   → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/mask/$ID?obj=0")"
echo "/mask(見えている部分) → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/mask/$ID?obj=0&visible=1")"
echo "/cutout → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/cutout/$ID?obj=0")"
echo "/view   → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/view/$ID")"
kill $SP 2>/dev/null
echo "-- サーバーの記録（最後の15行）"; tail -15 stage6_server_log.txt
echo "-- 空き容量"; df -h ~ | tail -1
echo "== 第6段階のテスト終了 =="
echo "このウィンドウは閉じてかまいません。"
