"""PICFORM 第5段階：物体ごとの輪郭（マスク）づくり

・第4段階で見つけた物体の「枠」を手がかりに、SAM 2.1（tiny）で物体ごとに輪郭を切り出す
  （中心の点だけには頼らない。枠全体を手がかりにする）
・マスクは物体ごとに独立して作る。重なった部分を無条件に削らない
・重なり（どれがどれの上にあるか）は記録しておき、「見えている部分だけ」のマスクも別に作る
・色が似ているだけではまとめない。輪郭がほぼ同じ（同じ物を2回見つけた）ときだけ1つにまとめ、名前の候補は残す

SAM 2.1 が使えないときは SAM（初代 base）に切り替える。MPS で動かないときは CPU に切り替える。
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
import numpy as np
import torch
import cv2
from PIL import Image

SAM2_ID = "facebook/sam2.1-hiera-tiny"
SAM1_ID = "facebook/sam-vit-base"


class Segmenter:
    def __init__(self, device: str):
        self.device = device
        self.kind = None          # "sam2" か "sam1"
        self.proc = self.model = None
        self.dev = device
        self.info = "未読み込み"

    def load(self, log=print):
        errors = []
        for kind, mid in (("sam2", SAM2_ID), ("sam1", SAM1_ID)):
            t = time.time()
            try:
                if kind == "sam2":
                    from transformers import Sam2Model, Sam2Processor
                    proc, model = Sam2Processor.from_pretrained(mid), Sam2Model.from_pretrained(mid).eval()
                else:
                    from transformers import SamModel, SamProcessor
                    proc, model = SamProcessor.from_pretrained(mid), SamModel.from_pretrained(mid).eval()
                try:
                    model, dev = model.to(self.device), self.device
                except Exception:
                    model, dev = model.to("cpu"), "cpu"
                self.kind, self.proc, self.model, self.dev = kind, proc, model, dev
                self.info = f"{mid}（{dev}、{time.time() - t:.1f}秒で読み込み）"
                if errors:
                    self.info += "  ※SAM 2.1は使えませんでした: " + errors[0]
                log("輪郭モデル: " + self.info)
                return
            except Exception as e:
                errors.append(f"{type(e).__name__}: {str(e)[:160]}")
        self.info = "読み込めませんでした（" + " / ".join(errors) + "）"
        raise RuntimeError(self.info)

    # ---------- SAM を動かす ----------
    def _post(self, outputs, inputs):
        pm = outputs.pred_masks.detach().float().cpu()
        if self.kind == "sam1":
            return self.proc.image_processor.post_process_masks(pm, inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        return self.proc.post_process_masks(pm, inputs["original_sizes"].cpu() if hasattr(inputs["original_sizes"], "cpu") else inputs["original_sizes"])[0]

    def _run(self, img, boxes, d):
        """boxes: [[x0,y0,x1,y1], ...] → (マスク[N,H,W] bool, 確からしさ[N])"""
        m = self.model if d == self.dev else self.model.to(d)
        inputs = self.proc(images=img, input_boxes=[boxes], return_tensors="pt")
        inputs = {k: (v.to(d) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = m(**inputs, multimask_output=False)
        masks = self._post(outputs, inputs)                 # [N, 1, H, W]
        masks = masks.reshape(len(boxes), -1, masks.shape[-2], masks.shape[-1])[:, 0].numpy() > 0.5
        sc = outputs.iou_scores.detach().float().cpu().reshape(len(boxes), -1)[:, 0].numpy()
        return masks, sc

    def _run_safe(self, img, boxes):
        try:
            return self._run(img, boxes, self.dev)
        except Exception as e:
            if self.dev == "cpu":
                raise
            self.model = self.model.to("cpu"); self.dev = "cpu"
            self.info += f" → 実行時にCPUへ切り替え（{type(e).__name__}）"
            return self._run(img, boxes, "cpu")

    def masks_for(self, img, boxes):
        """まとめて1回で計算。だめなら1個ずつ計算する"""
        try:
            return self._run_safe(img, boxes)
        except Exception:
            ms, ss = [], []
            for b in boxes:
                m, s = self._run_safe(img, [b])
                ms.append(m[0]); ss.append(s[0])
            return np.stack(ms), np.array(ss)

    # ---------- 全体の流れ ----------
    def segment(self, img: Image.Image, objects: list):
        """objects（第4段階の結果）に、輪郭・面積・重なり・前後関係を書き足して返す"""
        t0 = time.time()
        W, H = img.size
        if not objects:
            return {"objects": [], "merged": [], "timing": {"segment_s": 0.0}, "model": self.info}
        raw, sc = self.masks_for(img, [o["box"] for o in objects])
        objs = []
        for o, m, s in zip(objects, raw, sc):
            m = clean_mask(m, o["box"], W, H)
            area = int(m.sum())
            if area < 30:                                        # ほとんど何もない輪郭は使わない
                continue
            o = dict(o)
            o["mask_score"] = round(float(s) * 100)
            o["_m"] = m
            o["area"] = area
            o["area_ratio"] = round(area / (W * H) * 100, 2)     # 画像全体に対する割合（%）
            o["fill_ratio"] = round(area / max(1.0, o["size"][0] * o["size"][1]) * 100, 1)   # 枠の中を埋める割合（%）
            objs.append(o)

        # 「まとまり」を見分ける：中に2つ以上の物がほぼ収まっていて、それらで半分以上が埋まるもの（例：サンドイッチ全体）
        for o in objs:
            inside = [p for p in objs if p is not o and p["area"] < o["area"]
                      and np.logical_and(p["_m"], o["_m"]).sum() >= 0.8 * p["area"]]
            cover = np.zeros_like(o["_m"])
            for p in inside:
                cover |= p["_m"]
            o["_group"] = len(inside) >= 2 and np.logical_and(cover, o["_m"]).sum() >= 0.5 * o["area"]

        # 同じ物を2回見つけたもの（輪郭がほぼ同じ）だけ1つにまとめる。色が似ているだけではまとめない
        objs.sort(key=lambda o: -o["score"])
        keep, merged = [], []
        for o in objs:
            dup = None
            for k in keep:
                thr = 0.65 if (o["_group"] and k["_group"]) else 0.8
                if mask_iou(o["_m"], k["_m"]) > thr:
                    dup = k
                    break
            if dup is not None:
                dup.setdefault("other_labels", []).append(f"{o['label']}（{o['score']}%）")
                merged.append({"label": o["label"], "into": dup["label"]})
            else:
                keep.append(o)

        # 前後関係：重なっているとき、面積の小さい方（中に収まっている方）を上とする。マスクそのものは削らない
        keep.sort(key=lambda o: -o["area"])                      # 大きい物（背景側）から順に
        for z, o in enumerate(keep):
            o["id"] = z
            o["z"] = z                                            # 大きいほど手前
        for o in keep:
            o["overlaps"] = []
            above = np.zeros_like(o["_m"])
            for p in keep:
                if p is o:
                    continue
                inter = int(np.logical_and(o["_m"], p["_m"]).sum())
                if inter < 20:
                    continue
                o["overlaps"].append({"with": p["id"], "label": p["label"], "share": round(inter / o["area"] * 100, 1),
                                      "relation": "上に重なっている" if p["z"] > o["z"] else "下にある"})
                if p["z"] > o["z"]:
                    above |= p["_m"]
            vis = o["_m"] & ~above
            o["_v"] = vis
            o["visible_area"] = int(vis.sum())
            o["visible_ratio"] = round(o["visible_area"] / o["area"] * 100, 1)   # 見えている割合（%）
            o["role"] = "group" if o["_group"] else "object"     # group＝部品の集まり（サンドイッチ全体など）
            o["parts"] = [p["id"] for p in keep if p is not o and p["area"] < o["area"]
                          and np.logical_and(p["_m"], o["_m"]).sum() >= 0.8 * p["area"]] if o["_group"] else []
            o["polygons"] = polygons(o["_m"])
            ys, xs = np.nonzero(o["_m"])
            o["mask_box"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            o["mask_center"] = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]   # 輪郭の重心（枠の中心ではない）
        return {"objects": keep, "merged": merged, "timing": {"segment_s": round(time.time() - t0, 1)}, "model": self.info}


# ---------- 補助 ----------
def clean_mask(m, box, W, H):
    """枠から大きくはみ出した部分と小さなゴミを取り、小さな穴を埋める"""
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * 0.04 + 2, (y1 - y0) * 0.04 + 2
    lim = np.zeros_like(m)
    lim[max(0, int(y0 - py)):min(H, int(y1 + py) + 1), max(0, int(x0 - px)):min(W, int(x1 + px) + 1)] = True
    m = m & lim
    u = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(u, 8)
    if n > 2:
        biggest = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < max(25, biggest * 0.02):
                u[lab == i] = 0
    inv = (1 - u).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    small = max(25, int(u.sum() * 0.005))
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < small and x > 0 and y > 0 and x + w < W and y + h < H:
            u[lab == i] = 1
    return u.astype(bool)


def mask_iou(a, b):
    i = np.logical_and(a, b).sum()
    u = np.logical_or(a, b).sum()
    return i / u if u else 0.0


def polygons(m, max_n=4):
    """輪郭を点の列にする（第7段階でJSに渡す用）"""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:max_n]
    out = []
    for c in cs:
        if cv2.contourArea(c) < 20:
            continue
        c = cv2.approxPolyDP(c, 1.2, True)
        out.append([[int(p[0][0]), int(p[0][1])] for p in c])
    return out


def save_masks(seg_objects, folder, img=None):
    """masks/<id>.png（輪郭全体）、masks/<id>_visible.png（見えている部分）、cutouts/<id>.png（切り抜き）を保存"""
    from pathlib import Path
    folder = Path(folder)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    if img is not None:
        (folder / "cutouts").mkdir(exist_ok=True)
        rgba = np.array(img.convert("RGBA"))
    for o in seg_objects:
        Image.fromarray(o["_m"].astype(np.uint8) * 255).save(folder / "masks" / f"{o['id']}.png")
        Image.fromarray(o["_v"].astype(np.uint8) * 255).save(folder / "masks" / f"{o['id']}_visible.png")
        if img is not None:
            x0, y0, x1, y1 = o["mask_box"]
            c = rgba.copy(); c[..., 3] = o["_m"].astype(np.uint8) * 255
            Image.fromarray(c[y0:y1, x0:x1]).save(folder / "cutouts" / f"{o['id']}.png")


def public(seg_objects):
    """JSONに書ける形にする（マスクの配列そのものは外す）"""
    return [{k: v for k, v in o.items() if not k.startswith("_")} for o in seg_objects]
