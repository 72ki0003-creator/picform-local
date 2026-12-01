"""PICFORM 第4段階：物体検出

① 画像全体の理解：Florence-2 が画像の説明文と、写っている物の名前・位置を出す（決まった単語リストに頼らない）
② 物体の検出：Grounding DINO が、①で見つかった名前（＋よく出る構成要素の名前）で物体を一つずつ探し、枠と確からしさを出す
③ 重なった同じ枠を整理する

どのモデルも、まず MPS（MacのGPU）で動かし、動かなければ自動で CPU に切り替える。
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPSにない計算はCPUで補う

import time
import torch
from PIL import Image

GDINO_ID = "IDEA-Research/grounding-dino-tiny"
FLORENCE_IDS = ["florence-community/Florence-2-base", "microsoft/Florence-2-base"]

# Florence-2 が見落としがちな「構成要素」も一緒に探す（これだけに頼るわけではない）
EXTRA_LABELS = [
    "bread", "ham", "meat", "cheese", "egg", "lettuce", "leafy greens", "vegetable", "tomato", "noodles", "soup", "rice",
    "coffee", "drink", "ice cube", "straw", "glass", "cup", "mug", "plate", "bowl", "coaster", "tray", "napkin",
    "chopsticks", "spoon", "fork", "knife", "table", "chair", "stool", "floor", "wall", "window", "shelf",
    "plant", "flower", "tree", "sky", "person", "bag", "bottle", "phone", "book", "lamp",
]

# 小さい物・細い物・中身は見落としやすいので、基準を下げてもう一度だけ探す（第5段階で追加）
SECOND_PASS = ["ham", "sliced ham", "meat slice", "drinking straw", "straw", "drinking glass", "clear glass",
               "iced coffee", "coffee", "ice cube", "sandwich filling", "cheese slice",
               "coaster", "placemat", "table mat", "tomato", "napkin"]
SECOND_THR = (0.2, 0.18)


def _to(model, device):
    try:
        return model.to(device), device
    except Exception:
        return model.to("cpu"), "cpu"


class Detector:
    def __init__(self, device: str):
        self.device = device
        self.info = {"florence": "未読み込み", "gdino": "未読み込み"}
        self.florence = None
        self.gdino = None

    # ---------- 読み込み ----------
    def load(self, log=print):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        t = time.time()
        proc = AutoProcessor.from_pretrained(GDINO_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).eval()
        model, dev = _to(model, self.device)
        self.gdino = (proc, model, dev)
        self.info["gdino"] = f"{GDINO_ID}（{dev}、{time.time() - t:.1f}秒で読み込み）"
        log("Grounding DINO: " + self.info["gdino"])
        self.florence = None
        for fid in FLORENCE_IDS:
            t = time.time()
            try:
                try:
                    from transformers import Florence2ForConditionalGeneration
                    model = Florence2ForConditionalGeneration.from_pretrained(fid).eval()
                    proc = AutoProcessor.from_pretrained(fid)
                except Exception:
                    from transformers import AutoModelForCausalLM
                    model = AutoModelForCausalLM.from_pretrained(fid, trust_remote_code=True).eval()
                    proc = AutoProcessor.from_pretrained(fid, trust_remote_code=True)
                model, dev = _to(model, self.device)
                self.florence = (proc, model, dev)
                self.info["florence"] = f"{fid}（{dev}、{time.time() - t:.1f}秒で読み込み）"
                break
            except Exception as e:
                self.info["florence"] = f"読み込めませんでした（{fid}: {type(e).__name__}: {str(e)[:160]}）"
        log("Florence-2: " + self.info["florence"])

    # ---------- ① 画像全体の理解（Florence-2） ----------
    def _florence(self, img, task):
        proc, model, dev = self.florence
        def run(d):
            inputs = proc(text=task, images=img, return_tensors="pt")
            inputs = {k: (v.to(d) if hasattr(v, "to") else v) for k, v in inputs.items()}
            m = model if d == dev else model.to(d)
            with torch.no_grad():
                ids = m.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=512, num_beams=3, do_sample=False)
            text = proc.batch_decode(ids, skip_special_tokens=False)[0]
            return proc.post_process_generation(text, task=task, image_size=img.size)[task]
        try:
            return run(dev)
        except Exception:
            if dev == "cpu":
                raise
            self.florence = (proc, model.to("cpu"), "cpu")
            self.info["florence"] += " → 実行時にCPUへ切り替え"
            return run("cpu")

    def understand(self, img):
        out = {"caption": "", "labels": [], "regions": []}
        if not self.florence:
            return out
        try:
            out["caption"] = str(self._florence(img, "<MORE_DETAILED_CAPTION>")).strip()
        except Exception as e:
            out["caption_error"] = str(e)[:200]
        for task in ("<OD>", "<DENSE_REGION_CAPTION>"):
            try:
                r = self._florence(img, task)
                for b, l in zip(r.get("bboxes", []), r.get("labels", [])):
                    l = str(l).strip().lower()
                    if l:
                        out["regions"].append({"label": l, "box": [round(float(v), 1) for v in b], "task": task})
                        out["labels"].append(l)
            except Exception as e:
                out[task + "_error"] = str(e)[:200]
        return out

    # ---------- ② 物体の検出（Grounding DINO） ----------
    def _gdino(self, img, labels, box_thr, text_thr):
        proc, model, dev = self.gdino
        text = ". ".join(labels) + "."
        def run(d):
            inputs = proc(images=img, text=text, return_tensors="pt")
            inputs = {k: (v.to(d) if hasattr(v, "to") else v) for k, v in inputs.items()}
            m = model if d == dev else model.to(d)
            with torch.no_grad():
                outputs = m(**inputs)
            kw = dict(target_sizes=[img.size[::-1]], text_threshold=text_thr)
            try:
                res = proc.post_process_grounded_object_detection(outputs, inputs["input_ids"], threshold=box_thr, **kw)[0]
            except TypeError:
                res = proc.post_process_grounded_object_detection(outputs, inputs["input_ids"], box_threshold=box_thr, **kw)[0]
            names = res.get("text_labels", res.get("labels"))
            return [{"label": tidy_label(str(n), labels), "score": float(s), "box": [float(v) for v in b]} for n, s, b in zip(names, res["scores"].cpu(), res["boxes"].cpu())]
        try:
            return run(dev)
        except Exception:
            if dev == "cpu":
                raise
            self.gdino = (proc, model.to("cpu"), "cpu")
            self.info["gdino"] += " → 実行時にCPUへ切り替え"
            return run("cpu")

    def detect(self, img: Image.Image, box_thr=0.3, text_thr=0.25):
        t0 = time.time()
        u = self.understand(img)
        t1 = time.time()
        names = []
        for l in u["labels"] + EXTRA_LABELS:
            l = l.strip().lower()
            if l and l not in names and len(l) < 40 and len(l.split()) <= 4:   # 長い説明文は探す名前に使わない
                names.append(l)
        found = []
        for i in range(0, len(names), 12):          # Grounding DINO の文字数制限に合わせて分けて探す
            found += self._gdino(img, names[i:i + 12], box_thr, text_thr)
        found = [f for f in found if f["label"]]
        first = nms(found)
        # 2回目：見落としやすい物だけ、基準を下げて探す。1回目と同じ場所の物は増やさない
        extra = []
        for i in range(0, len(SECOND_PASS), 12):
            extra += self._gdino(img, SECOND_PASS[i:i + 12], *SECOND_THR)
        for e in nms([e for e in extra if e["label"]]):
            if any(iou(e["box"], k["box"]) > 0.6 for k in first):
                continue
            e["pass"] = 2
            first.append(e)
        objs = nms(first)
        for k, o in enumerate(objs):
            o["id"] = k
            o["box"] = [round(v, 1) for v in o["box"]]
            o["score"] = round(o["score"] * 100)
            x0, y0, x1, y1 = o["box"]
            o["center"] = [round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)]
            o["size"] = [round(x1 - x0, 1), round(y1 - y0, 1)]
        return {"caption": u["caption"], "florence_labels": sorted(set(u["labels"])), "objects": objs,
                "timing": {"understand_s": round(t1 - t0, 1), "detect_s": round(time.time() - t1, 1)}, "second_pass": sum(1 for o in objs if o.get("pass") == 2), "models": dict(self.info)}


def tidy_label(text, queries):
    """Grounding DINO は隣り合った名前をつなげて返すことがある（例: "sliced ham meat slice"）。
    探した名前のうち、いちばんよく当てはまるもの1つに直す"""
    t = text.strip().lower()
    if not t or t in queries:
        return t
    words = set(t.split())
    best, score = t, 0.0
    for q in queries:
        qw = q.split()
        if all(w in words for w in qw):
            sc = len(qw) + (1 if q in t else 0) - 0.01 * t.find(q.split()[0])
            if sc > score:
                best, score = q, sc
    return best


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def nms(dets):
    """同じ物を2回見つけた枠をまとめる（違う名前でもほぼ同じ枠なら、確からしい方を残す）"""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if any(iou(d["box"], k["box"]) > (0.6 if d["label"] == k["label"] else 0.85) for k in keep):
            continue
        keep.append(d)
    return keep[:40]
