#!/bin/bash
# 第5段階：物体ごとの輪郭（マスク）づくりを、サンドイッチの写真で試す
cd "$(dirname "$0")"
exec > >(tee stage5_log.txt) 2>&1
echo "== 第5段階：物体ごとの輪郭（マスク）のテスト（2回目） =="; date
FREE=$(df -g ~ | tail -1 | awk '{print $4}'); echo "空き容量: ${FREE}GB"
if [ "$FREE" -lt 3 ]; then echo "空き容量が3GBより少ないため中止しました。"; exit 1; fi
source "$HOME/picform-venv/bin/activate"
python -c "import transformers; print('transformers', transformers.__version__)"
python -c "from transformers import Sam2Model, Sam2Processor; print('SAM 2.1 を使えます')" || echo "SAM 2.1 が見つからないので、初代SAMに切り替えます"

echo; echo "-- テスト1：プログラムから直接（初回は輪郭モデル 約0.2GB をダウンロードします）"
python test_stage5.py || echo "!! テスト1でエラーが出ました"
python - <<'PY'
import json
r = json.load(open("test_images/stage5/result.json"))
print("まとまり（group）:", [(o["id"], o["label"], o["parts"]) for o in r["objects"] if o.get("role") == "group"])
print("同じ物としてまとめた:", r["merged"])
PY

echo; echo "-- テスト2：サーバー経由（ブラウザと同じ道筋）"
OLD=$(lsof -ti tcp:8000 2>/dev/null)
if [ -n "$OLD" ]; then echo "前に起動したサーバーが動いていたので止めます（PID $OLD）"; kill $OLD; sleep 2; fi
python server.py --no-browser > stage5_server_log.txt 2>&1 &
SP=$!
for i in $(seq 1 150); do
  R=$(curl -s http://127.0.0.1:8000/health | python -c "import sys,json; print(json.load(sys.stdin)['ready'])" 2>/dev/null)
  [ "$R" = "True" ] && break; sleep 2
done
echo "サーバーのモデル準備: $R"
curl -s -F "file=@test_images/sandwich.jpg" http://127.0.0.1:8000/analyze > /tmp/picform_s5.json
python - <<'PY'
import json
j = json.load(open("/tmp/picform_s5.json"))
if "objects" not in j or "timing" not in j:
    print("解析エラー:", j); raise SystemExit
print("ID", j["id"], " 物体", len(j["objects"]), "個 ", j["timing"])
for o in j["objects"]:
    print(f"  #{o['id']:>2} {o['label']:<22} 輪郭{o['mask_score']:>3}%  見えている{o['visible_ratio']:>5}%  {o['mask_url']}")
open("/tmp/picform_s5_id", "w").write(j["id"])
PY
ID=$(cat /tmp/picform_s5_id 2>/dev/null)
echo "/mask   → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/mask/$ID?obj=0")"
echo "/mask(見えている部分) → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/mask/$ID?obj=0&visible=1")"
echo "/cutout → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/cutout/$ID?obj=0")"
echo "/view   → HTTP $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8000/view/$ID")"
kill $SP 2>/dev/null
echo "-- サーバーの記録（最後の15行）"; tail -15 stage5_server_log.txt
echo "-- 空き容量"; df -h ~ | tail -1
echo "== 第5段階のテスト終了 =="
echo "このウィンドウは閉じてかまいません。"
