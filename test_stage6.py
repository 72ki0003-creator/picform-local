"""第6段階のテスト：名前の直しと 自然物／人工物／未判定 の分類

サンドイッチの写真と、ケーキの写真（あなたがブラウザで開いた写真）の2枚で試す。
保存先: test_images/stage6/<写真名>_sheet.jpg（分類の色つき切り抜き一覧）, <写真名>.json
"""
import json, time
from pathlib import Path
from PIL import Image, ImageDraw
import server
from detector import Detector
from segmenter import Segmenter, public
from classifier import Classifier

BASE = Path(__file__).resolve().parent
OUT = BASE / "test_images" / "stage6"
OUT.mkdir(parents=True, exist_ok=True)
det, seg, cls = Detector(server.DEVICE), Segmenter(server.DEVICE), Classifier(server.DEVICE)
t = time.time(); det.load(); seg.load(); cls.load(); print(f"モデルの読み込み: {time.time() - t:.1f}秒  計算デバイス: {server.DEVICE}")

COL = {"natural": (79, 157, 91), "artificial": (74, 111, 181), "undecided": (150, 150, 150)}
for name in ["sandwich.jpg", "cake.jpg"]:
    p = BASE / "test_images" / name
    if not p.exists():
        print(f"\n{name} がないのでとばします"); continue
    img = Image.open(p).convert("RGB")
    d = det.detect(img)
    s = seg.segment(img, d["objects"])
    c = cls.classify(img, s["objects"], d["caption"], det)
    objs = s["objects"]
    print(f"\n===== {name} {img.size}  物体 {len(objs)}個  時間: 理解{d['timing']['understand_s']} 検出{d['timing']['detect_s']} 輪郭{s['timing']['segment_s']} 分類{c['timing']['classify_s']}秒")
    print("説明:", d["caption"][:200])
    if c.get("region_error"):
        print("!! 場所の説明ができませんでした:", c["region_error"])
    for o in objs:
        g = "・まとまり" if o.get("role") == "group" else ""
        print(f"  #{o['id']:>2} {o['category_ja']:<4} {o['natural_score']:>3}  {o['detected_label'][:18]:<18} → {o['name']}（{o['name_ja']}）{g}")
        print(f"        候補: {'、'.join(o['name_candidates'][:3])}  場所の説明: {o['region_description'][:70]}")
        extra = [r for r in o["reasons"][2:]]
        if extra:
            print("        確認:", "／".join(extra))
    cnt = {k: sum(1 for o in objs if o["category"] == k) for k in COL}
    print(f"  合計: 自然物 {cnt['natural']}・人工物 {cnt['artificial']}・未判定 {cnt['undecided']}")

    cell, n = 170, 5
    rows = (len(objs) + n - 1) // n
    sh = Image.new("RGB", (cell * n, max(1, rows) * (cell + 34)), (240, 240, 240))
    dr = ImageDraw.Draw(sh)
    arr = img.convert("RGBA")
    for i, o in enumerate(objs):
        x, y = (i % n) * cell, (i // n) * (cell + 34)
        dr.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], fill=(205, 205, 205), outline=COL[o["category"]], width=5)
        x0, y0, x1, y1 = o["mask_box"]
        cut = arr.crop((x0, y0, x1, y1)); a = Image.fromarray((o["_m"][y0:y1, x0:x1] * 255).astype("uint8"))
        cut.putalpha(a); cut.thumbnail((cell - 14, cell - 14))
        sh.paste(cut, (x + (cell - cut.width) // 2, y + (cell - cut.height) // 2), cut)
        dr.text((x + 4, y + cell + 2), f"#{o['id']} {o['name'][:22]}", fill=(0, 0, 0))
        dr.text((x + 4, y + cell + 16), f"{ {'natural': 'NATURAL', 'artificial': 'MAN-MADE', 'undecided': '?'}[o['category']] } {o['natural_score']}", fill=COL[o["category"]])
    stem = name.rsplit(".", 1)[0]
    sh.save(OUT / f"{stem}_sheet.jpg", quality=90)
    (OUT / f"{stem}.json").write_text(json.dumps({"caption": d["caption"], "objects": public(objs), "merged": s["merged"]}, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n保存しました: test_images/stage6/")
