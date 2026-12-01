"""第4段階のテスト：サンドイッチの写真で物体検出を行い、結果の画像とJSONを保存する"""
import json, sys, time
from pathlib import Path
from PIL import Image, ImageDraw
import server   # 計算デバイスの選び方を共通にする
from detector import Detector

BASE = Path(__file__).resolve().parent
img_path = BASE / "test_images" / "sandwich.jpg"
img = Image.open(img_path).convert("RGB")
print(f"テスト画像: {img_path.name} {img.size}  計算デバイス: {server.DEVICE}")
det = Detector(server.DEVICE)
t = time.time(); det.load(); print(f"モデルの読み込み: {time.time() - t:.1f}秒")
r = det.detect(img)
print("\n画像の説明（Florence-2）:", r["caption"])
print("Florence-2が見つけた名前:", ", ".join(r["florence_labels"]) or "（なし）")
print(f"\n検出した物体: {len(r['objects'])}個  （理解 {r['timing']['understand_s']}秒 / 検出 {r['timing']['detect_s']}秒）")
for o in r["objects"]:
    print(f"  {o['id']:>2}  {o['label']:<22} {o['score']:>3}%  枠 {o['box']}")
want = ["bread", "ham", "lettuce|leafy|vegetable|greens", "glass", "coffee|drink", "ice", "straw", "plate", "coaster", "table", "chair"]
print("\n確認したい物体:")
for w in want:
    hit = [o for o in r["objects"] if any(k in o["label"] for k in w.split("|"))]
    print(f"  {'○' if hit else '×'} {w.split('|')[0]:<10} {', '.join(f'{o['label']}({o['score']}%)' for o in hit[:3])}")
out = img.copy(); dr = ImageDraw.Draw(out)
for o in r["objects"]:
    dr.rectangle(o["box"], outline=(255, 60, 120), width=3); dr.text((o["box"][0] + 4, o["box"][1] + 2), f"{o['id']} {o['label']} {o['score']}%", fill=(255, 255, 0))
out.save(BASE / "test_images" / "sandwich_stage4.jpg", quality=92)
(BASE / "test_images" / "sandwich_stage4.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n枠を描いた画像: test_images/sandwich_stage4.jpg")
print("モデル:", json.dumps(r["models"], ensure_ascii=False))
