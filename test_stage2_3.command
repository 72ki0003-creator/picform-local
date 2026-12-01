#!/bin/bash
# 第2・3段階の自動テスト：サーバーを起動 → 画面・状態・画像の受け取り・結果の取得を確認 → サーバーを止める
cd "$(dirname "$0")"
exec > >(tee stage2_3_log.txt) 2>&1
echo "== 第2・3段階のテスト =="; date
source "$HOME/picform-venv/bin/activate"
python server.py --no-browser &
PID=$!
for i in $(seq 1 30); do curl -s http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
echo; echo "-- GET /health"; curl -s http://127.0.0.1:8000/health; echo
echo; echo "-- GET /（画面）"; curl -s -o /dev/null -w "HTTP %{http_code} / %{size_download} bytes\n" http://127.0.0.1:8000/
IMG=$(ls ../*.png 2>/dev/null | head -1)
echo; echo "-- POST /analyze（テスト画像: $(basename "$IMG")）"
R=$(curl -s -F "file=@$IMG" http://127.0.0.1:8000/analyze); echo "$R"
ID=$(echo "$R" | python -c "import sys,json; print(json.load(sys.stdin).get('id',''))" 2>/dev/null)
echo; echo "-- GET /results/$ID"; curl -s "http://127.0.0.1:8000/results/$ID"; echo
echo; echo "-- GET /mask/$ID（第5段階までは404が正しい）"; curl -s -w "\nHTTP %{http_code}\n" "http://127.0.0.1:8000/mask/$ID?obj=0"
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo; echo "== テスト終了 =="
echo "このウィンドウは閉じてかまいません。"
