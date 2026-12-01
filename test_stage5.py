"""第5段階のテスト：サンドイッチの写真で 検出 → 物体ごとの輪郭 を行い、確認用の画像を保存する

保存先: test_images/stage5/
  overlay.jpg   … 物体ごとに色を塗った画像
  sheet.jpg     … 物体ごとの切り抜き一覧（番号・名前つき）
  masks/<番号>.png, masks/<番号>_visible.png, cutouts/<番号>.png, result.json
"""
import json, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import server
from detector import Detector
from segmenter import Segmenter, save_masks, public

BASE = Path(__file__).resolve().parent
OUT = BASE / "test_images" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
img = Image.open(BASE / "test_images" / "sandwich.jpg").convert("RGB")
W, H = img.size
print(f"テスト画像: sandwich.jpg {img.size}  計算デバイス: {server.DEVICE}")

det, seg = Detector(server.DEVICE), Segmenter(server.DEVICE)
t = time.time(); det.load(); seg.load(); print(f"モデルの読み込み: {time.time() - t:.1f}秒")

d = det.detect(img)
print(f"\n検出: {len(d['objects'])}個（うち2回目の探し直しで追加 {d['second_pass']}個）  理解 {d['timing']['understand_s']}秒 / 検出 {d['timing']['detect_s']}秒")
s = seg.segment(img, d["objects"])
objs = s["objects"]
print(f"輪郭: {len(objs)}個  {s['timing']['segment_s']}秒  モデル: {s['model']}")
if s["merged"]:
    print("同じ物としてまとめたもの:", ", ".join(f"{m['label']}→{m['into']}" for m in s["merged"]))

print("\n番号 名前                    検出% 輪郭% 画像の% 枠を埋める% 見えている% 重なり")
for o in objs:
    ov = "、".join(f"{x['label']}が{x['relation'].replace('上に重なっている', '上').replace('下にある', '下')}" for x in o["overlaps"][:3])
    tag = "（探し直し）" if o.get("pass") == 2 else ""
    print(f"{o['id']:>3}  {(o['label'] + tag):<24}{o['score']:>4} {o['mask_score']:>5} {o['area_ratio']:>7} {o['fill_ratio']:>10} {o['visible_ratio']:>10}  {ov}")

want = ["bread", "ham", "lettuce|leafy|vegetable|greens", "glass", "coffee|drink", "ice", "straw", "plate", "coaster", "table", "chair"]
print("\n確認したい物体（輪郭まで作れたか）:")
for w in want:
    hit = [o for o in objs if any(k in (o["label"] + " " + " ".join(o.get("other_labels", []))) for k in w.split("|"))]
    print(f"  {'○' if hit else '×'} {w.split('|')[0]:<10} " + ", ".join(f"#{o['id']} {o['label']}" for o in hit[:3]))

# 色を塗った画像
rng = np.random.default_rng(3)
cols = [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in objs]
base = np.array(img).astype(np.float32)
for o, c in zip(objs, cols):                              # 奥から順に塗る
    m = o["_m"]
    base[m] = base[m] * 0.45 + np.array(c) * 0.55
ov = Image.fromarray(base.astype(np.uint8)); dr = ImageDraw.Draw(ov)
for o, c in zip(objs, cols):
    for poly in o["polygons"]:
        if len(poly) > 2:
            dr.line([tuple(p) for p in poly] + [tuple(poly[0])], fill=c, width=2)
    x, y = o["mask_center"]
    dr.rectangle([x - 2, y - 7, x + 8 * len(str(o["id"])) + 2, y + 7], fill=(0, 0, 0))
    dr.text((x, y - 6), str(o["id"]), fill=(255, 255, 255))
ov.save(OUT / "overlay.jpg", quality=92)

# 切り抜き一覧
save_masks(objs, OUT, img)
cell, cols_n = 180, 5
rows_n = (len(objs) + cols_n - 1) // cols_n
sheet = Image.new("RGB", (cell * cols_n, (cell + 22) * max(1, rows_n)), (235, 235, 235))
sd = ImageDraw.Draw(sheet)
for i, o in enumerate(objs):
    cx, cy = (i % cols_n) * cell, (i // cols_n) * (cell + 22)
    for yy in range(0, cell, 12):                          # 市松模様（透明がわかるように）
        for xx in range(0, cell, 12):
            if (xx // 12 + yy // 12) % 2:
                sd.rectangle([cx + xx, cy + yy, cx + xx + 11, cy + yy + 11], fill=(210, 210, 210))
    cut = Image.open(OUT / "cutouts" / f"{o['id']}.png")
    cut.thumbnail((cell - 10, cell - 10))
    sheet.paste(cut, (cx + (cell - cut.width) // 2, cy + (cell - cut.height) // 2), cut)
    sd.text((cx + 4, cy + cell + 4), f"#{o['id']} {o['label'][:22]}", fill=(0, 0, 0))
sheet.save(OUT / "sheet.jpg", quality=90)

res = {"caption": d["caption"], "objects": public(objs), "merged": s["merged"],
       "timing": {**d["timing"], **s["timing"]}, "models": {**d["models"], "segmenter": s["model"]}}
(OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n保存しました: test_images/stage5/overlay.jpg, sheet.jpg, masks/, cutouts/, result.json")
