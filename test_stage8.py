"""第8段階：実際の写真で精度を確かめる

サーバーと同じ流れ（検出 → 輪郭 → 名前の直し・分類）で2枚の写真を処理し、
確認したい物体ごとに「見つかったか」「分類が正しいか」を表にする。
保存先: test_images/stage8/<写真名>_sheet.jpg, <写真名>.json, report.txt
"""
import json, time
from pathlib import Path
from PIL import Image, ImageDraw
import server
from detector import Detector
from segmenter import Segmenter, public
from classifier import Classifier

BASE = Path(__file__).resolve().parent
OUT = BASE / "test_images" / "stage8"
OUT.mkdir(parents=True, exist_ok=True)

# 確認したい物体：（表示名, 名前に含まれていればよい言葉, 正しい分類）
CHECKS = {
    "sandwich.jpg": [
        ("パン", "bread|toast", "natural"), ("ハム", "ham|meat", "natural"),
        ("野菜", "lettuce|greens|vegetable|leaf|leaves|arugula|tomato", "natural"),
        ("グラス", "glass|cup|mug", "artificial"), ("コーヒー", "coffee|drink|latte", "natural"),
        ("氷", "ice|cube", "natural"), ("ストロー", "straw", "artificial"), ("皿", "plate|dish", "artificial"),
        ("コースター", "coaster|mat|placemat", "artificial"), ("テーブル", "table", "artificial"),
        ("椅子", "chair|stool", "artificial"),
    ],
    "cake.jpg": [
        ("いちご", "strawberr", "natural"), ("ケーキ", "cake|dessert|shortcake|mousse|cheesecake", "natural"),
        ("クリーム", "cream|frosting", "natural"), ("コーヒー", "coffee|latte|drink", "natural"),
        ("グラス", "glass|cup|mug", "artificial"), ("皿", "plate|dish", "artificial"), ("トレー", "tray|mat", "artificial"),
        ("フォーク・スプーン", "fork|spoon|cutlery|knife", "artificial"), ("ストロー", "straw", "artificial"),
        ("テーブル", "table", "artificial"),
    ],
}
JA = {"natural": "自然物", "artificial": "人工物", "undecided": "未判定"}
COL = {"natural": (79, 157, 91), "artificial": (74, 111, 181), "undecided": (150, 150, 150)}

det, seg, cls = Detector(server.DEVICE), Segmenter(server.DEVICE), Classifier(server.DEVICE)
t = time.time(); det.load(); seg.load(); cls.load(); print(f"モデルの読み込み: {time.time() - t:.1f}秒  計算デバイス: {server.DEVICE}")
report = []
total = {"found": 0, "right": 0, "n": 0}
for name, checks in CHECKS.items():
    p = BASE / "test_images" / name
    if not p.exists():
        print(f"{name} がないのでとばします"); continue
    img = Image.open(p).convert("RGB")
    k = min(1, 900 / max(img.size))                       # ブラウザと同じ大きさ（長い辺900px）にそろえる
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    t = time.time()
    d = det.detect(img); s = seg.segment(img, d["objects"]); c = cls.classify(img, s["objects"], d["caption"], det)
    objs = s["objects"]; sec = time.time() - t
    lines = [f"===== {name} {img.size}  物体 {len(objs)}個  {sec:.1f}秒"]
    for o in objs:
        g = "・まとまり" if o.get("role") == "group" else ""
        lines.append(f"  #{o['id']:>2} {o['category_ja']:<4} {o['detected_label'][:18]:<18} → {o['name']}（{o['name_ja']}）{g}  ／{'／'.join(o['reasons'][2:])}")
    lines.append("  -- 確認したい物体 --")
    for label, keys, want in checks:
        hits = [o for o in objs if any(kw in (o["name"] + " " + o["detected_label"] + " " + " ".join(o.get("other_labels", []))).lower() for kw in keys.split("|"))]
        right = [o for o in hits if o["category"] == want]
        total["n"] += 1; total["found"] += bool(hits); total["right"] += bool(right)
        mark = "○" if right else ("△" if hits else "×")
        desc = "、".join(f"#{o['id']} {o['name']}={o['category_ja']}" for o in hits[:3]) or "見つからない"
        lines.append(f"  {mark} {label:<8}（正しくは{JA[want]}）  {desc}")
    print("\n".join(lines)); report += lines
    # 分類の色つき一覧
    cell, n = 170, 5; rows = (len(objs) + n - 1) // n
    sh = Image.new("RGB", (cell * n, max(1, rows) * (cell + 34)), (240, 240, 240)); dr = ImageDraw.Draw(sh); arr = img.convert("RGBA")
    for i, o in enumerate(objs):
        x, y = (i % n) * cell, (i // n) * (cell + 34)
        dr.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], fill=(205, 205, 205), outline=COL[o["category"]], width=5)
        x0, y0, x1, y1 = o["mask_box"]; cut = arr.crop((x0, y0, x1, y1))
        cut.putalpha(Image.fromarray((o["_m"][y0:y1, x0:x1] * 255).astype("uint8"))); cut.thumbnail((cell - 14, cell - 14))
        sh.paste(cut, (x + (cell - cut.width) // 2, y + (cell - cut.height) // 2), cut)
        dr.text((x + 4, y + cell + 2), f"#{o['id']} {o['name'][:22]}", fill=(0, 0, 0))
        dr.text((x + 4, y + cell + 16), {"natural": "NATURAL", "artificial": "MAN-MADE", "undecided": "?"}[o["category"]], fill=COL[o["category"]])
    stem = name.rsplit(".", 1)[0]
    sh.save(OUT / f"{stem}_sheet.jpg", quality=90)
    (OUT / f"{stem}.json").write_text(json.dumps({"caption": d["caption"], "objects": public(objs)}, ensure_ascii=False, indent=2), encoding="utf-8")
summary = f"\n合計: 確認したい物体 {total['n']}個のうち、見つかった {total['found']}個・分類まで正しい {total['right']}個"
print(summary); report.append(summary)
(OUT / "report.txt").write_text("\n".join(report), encoding="utf-8")
print("保存しました: test_images/stage8/")
