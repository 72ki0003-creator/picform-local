"""PICFORM 第6段階：名前の直しと「自然物／人工物／未判定」の分類

① 名前の候補を集める（決まった単語リストに頼らない）
   ・検出したときの名前、同じ物としてまとめた別名
   ・その物体だけを切り抜いた画像を Florence-2 に説明させた文の言葉
   ・画像全体の説明文の言葉、ほかの物体の名前
② CLIP で、切り抜いた画像にいちばん合う名前を選ぶ
③ 分類：CLIP で「画像の見た目」と「名前の意味」の両方から、自然物か人工物かを判断する
   ・加工した食べ物（パン・ケーキ・ハムなど）や飲み物も自然物
④ 確認：見た目と名前で判断が分かれた／小さすぎる／輪郭が不確か → 未判定
   ・まとまり（サンドイッチ全体など）は、中の部品の分類からも確かめる
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import re
import time
import numpy as np
import torch
from PIL import Image

CLIP_IDS = ["openai/clip-vit-base-patch16", "openai/clip-vit-base-patch32"]

NATURAL_PROMPTS = [
    "food", "a dish of cooked food", "a dessert or cake", "bread", "a sandwich", "meat or ham", "cheese",
    "a fruit", "vegetables or leaves", "a drink or beverage", "coffee or tea", "ice", "water",
    "a plant", "flowers", "a tree", "grass", "an animal", "a person", "the sky", "rocks or stones", "soil or sand",
]
ARTIFICIAL_PROMPTS = [
    "furniture", "a table", "a chair", "tableware", "a plate or dish", "a cup or glass", "cutlery such as a fork or spoon",
    "a tray", "a straw", "a coaster or mat", "a bottle", "a container", "a building or wall", "a floor",
    "a machine or device", "a vehicle", "clothing or fabric", "a bag", "paper or a book", "a plastic object",
    "a metal object", "a sign or label", "a lamp", "a window", "a toy",
]

STOP = set("""a an the of on in with and or is are was were to at by for from it its this that there these those
image images shows show showing shown photo photograph picture close closeup close-up up top bottom side sides front back left right
next small large big little tall short long two three four one some several many other another appears appear appearing be been being
has have having looks look looking made filled sticking out also which while into onto near behind above below over under beneath
placed sitting sits background foreground view middle center centre corner part parts piece pieces edge edges surface area
white black red blue green yellow brown pink orange purple gray grey golden light dark clear bright pale colored coloured
it's they them their its very slightly partially visible seen can see we you there's what like such as well
iced creamy fresh topped covered decorated drizzled sliced shaped round square wooden plastic metal metallic glass-like
""".split())

JA = {
    "bread": "パン", "toast": "トースト", "sandwich": "サンドイッチ", "ham": "ハム", "sliced ham": "ハム", "meat": "肉",
    "cheese": "チーズ", "egg": "卵", "lettuce": "レタス", "leafy greens": "葉物野菜", "arugula": "ルッコラ",
    "vegetable": "野菜", "vegetables": "野菜", "tomato": "トマト", "strawberry": "いちご", "fruit": "果物",
    "cake": "ケーキ", "shortcake": "ショートケーキ", "dessert": "デザート", "cream": "クリーム", "whipped cream": "ホイップクリーム",
    "frosting": "クリーム", "coffee": "コーヒー", "iced coffee": "アイスコーヒー", "latte": "ラテ", "drink": "飲み物",
    "tea": "お茶", "milk": "牛乳", "juice": "ジュース", "water": "水", "ice": "氷", "ice cube": "氷",
    "glass": "グラス", "drinking glass": "グラス", "clear glass": "グラス", "cup": "カップ", "coffee cup": "コーヒーカップ",
    "mug": "マグカップ", "straw": "ストロー", "drinking straw": "ストロー", "plate": "皿", "dish": "皿", "bowl": "ボウル",
    "tray": "トレー", "coaster": "コースター", "placemat": "ランチョンマット", "table mat": "ランチョンマット", "napkin": "ナプキン",
    "fork": "フォーク", "spoon": "スプーン", "knife": "ナイフ", "cutlery": "カトラリー", "chopsticks": "箸",
    "table": "テーブル", "chair": "椅子", "stool": "スツール", "floor": "床", "wall": "壁", "window": "窓",
    "person": "人", "hand": "手", "plant": "植物", "flower": "花", "tree": "木", "leaf": "葉", "leaves": "葉",
    "sky": "空", "bottle": "ボトル", "bag": "かばん", "phone": "スマートフォン", "book": "本", "lamp": "ランプ",
}
CAT_JA = {"natural": "自然物", "artificial": "人工物", "undecided": "未判定"}


VAGUE = set("object objects thing things item items texture pattern pair set couple bunch group hole handle swirl swirls edge shape shapes model 3d design detail details sole".split())


def nounish(w):
    """物の名前らしい言葉か（形容詞・動詞の形やあいまいな言葉を外す）"""
    return not (w in STOP or w in VAGUE or len(w) < 3 or w.endswith("ly") or (w.endswith("ed") and len(w) > 5)
                or w.endswith("ful") or w.endswith("-colored") or w.endswith("-coloured") or w.endswith("ish"))


def words_to_candidates(text):
    """説明文から、名前になりそうな言葉（1語・2語）を取り出す。2語は「形容詞＋名前」もありにする（iced coffee など）"""
    out = []
    for sent in re.split(r"[.,;:!?()]", str(text).lower()):
        ws = [w for w in re.findall(r"[a-z][a-z\-']+", sent)]
        for i, w in enumerate(ws):
            if nounish(w):
                out.append(w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 4 else w)
            if i + 1 < len(ws) and w not in STOP and w not in VAGUE and len(w) >= 3 and nounish(ws[i + 1]):
                out.append(f"{w} {ws[i + 1]}")
    return out


def region_description(det, img, box):
    """Florence-2 に、写真の中のその場所（まわりも含む）が何かを説明させる"""
    import re as _re
    proc, model, dev = det.florence
    W, H = img.size
    q = lambda v, s: max(0, min(999, int(v / s * 1000)))
    task = "<REGION_TO_DESCRIPTION>"
    prompt = task + "".join(f"<loc_{q(v, s)}>" for v, s in zip(box, (W, H, W, H)))
    inputs = proc(text=prompt, images=img, return_tensors="pt")
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=40, num_beams=3, do_sample=False)
    text = proc.batch_decode(ids, skip_special_tokens=False)[0]
    try:
        r = proc.post_process_generation(text, task=task, image_size=img.size)
        r = r.get(task, r) if isinstance(r, dict) else r
    except Exception:
        r = text
    return _re.sub(r"<[^>]+>", " ", str(r)).strip()


def strip_score(label):
    return re.sub(r"（.*?）", "", label).strip().lower()


class Classifier:
    def __init__(self, device):
        self.device = device
        self.dev = device
        self.info = "未読み込み"
        self.model = self.proc = None

    def load(self, log=print):
        from transformers import CLIPModel, CLIPProcessor
        errs = []
        for mid in CLIP_IDS:
            t = time.time()
            try:
                proc = CLIPProcessor.from_pretrained(mid)
                model = CLIPModel.from_pretrained(mid).eval()
                try:
                    model, dev = model.to(self.device), self.device
                except Exception:
                    model, dev = model.to("cpu"), "cpu"
                self.proc, self.model, self.dev = proc, model, dev
                self.info = f"{mid}（{dev}、{time.time() - t:.1f}秒で読み込み）"
                log("分類モデル: " + self.info)
                return
            except Exception as e:
                errs.append(f"{type(e).__name__}: {str(e)[:160]}")
        self.info = "読み込めませんでした（" + " / ".join(errs) + "）"
        raise RuntimeError(self.info)

    # ---------- CLIP：画像と言葉を同じ物差しの数字にする ----------
    def _embed(self, images, texts, d):
        m = self.model if d == self.dev else self.model.to(d)
        imgs = images or [Image.new("RGB", (32, 32), (128, 128, 128))]
        inputs = self.proc(text=texts, images=imgs, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: (v.to(d) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = m(**inputs)
        ie = out.image_embeds.float().cpu().numpy()
        te = out.text_embeds.float().cpu().numpy()
        ie /= np.linalg.norm(ie, axis=1, keepdims=True)
        te /= np.linalg.norm(te, axis=1, keepdims=True)
        return ie, te

    def embed(self, images, texts):
        try:
            return self._embed(images, texts, self.dev)
        except Exception as e:
            if self.dev == "cpu":
                raise
            self.model = self.model.to("cpu"); self.dev = "cpu"
            self.info += f" → 実行時にCPUへ切り替え（{type(e).__name__}）"
            return self._embed(images, texts, "cpu")

    # ---------- 全体の流れ ----------
    def classify(self, img: Image.Image, objs: list, caption: str = "", det=None):
        """objs（第5段階の結果・マスク入り）に name / name_ja / category などを書き足す"""
        t0 = time.time()
        if not objs:
            return {"timing": {"classify_s": 0.0}, "model": self.info}
        arr = np.array(img.convert("RGB"))
        W, H = img.size

        # 切り抜き画像を作る（物体だけ＝灰色背景、まわりも少し含めたもの）
        masked, context = [], []
        for o in objs:
            x0, y0, x1, y1 = o["mask_box"]
            px, py = int((x1 - x0) * 0.08) + 4, int((y1 - y0) * 0.08) + 4
            X0, Y0, X1, Y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
            sub = arr[Y0:Y1, X0:X1].copy()
            # まとまり（中に部品があるもの）は、部品に隠れていない部分（グラスの縁など）で名前と分類を決める
            use_v = o.get("role") == "group" and o.get("visible_ratio", 100) < 60 and o.get("visible_area", 0) >= 150
            o["_judged_on"] = "visible" if use_v else "whole"
            mk = (o["_v"] if use_v else o["_m"])[Y0:Y1, X0:X1]
            sub[~mk] = 128
            masked.append(Image.fromarray(sub))
            cx0, cy0 = max(0, x0 - (x1 - x0) // 4), max(0, y0 - (y1 - y0) // 4)
            cx1, cy1 = min(W, x1 + (x1 - x0) // 4), min(H, y1 + (y1 - y0) // 4)
            context.append(Image.fromarray(arr[cy0:cy1, cx0:cx1]))

        # ① 名前の候補
        crop_caps = []
        for o in objs:
            cap = ""
            if det is not None and getattr(det, "florence", None) and o["area_ratio"] >= 0.05:
                try:
                    cap = region_description(det, img, o["mask_box"])
                except Exception as e:
                    cap = ""
                    self.region_error = f"{type(e).__name__}: {str(e)[:120]}"
            crop_caps.append(cap)
        scene = words_to_candidates(caption)
        all_labels = [strip_score(o["label"]) for o in objs]
        cand_sets = []
        for o, cap in zip(objs, crop_caps):
            own = [strip_score(o["label"])] + [strip_score(x) for x in o.get("other_labels", [])]
            mine = words_to_candidates(cap)
            cs = []
            for c in own + mine + scene + all_labels:
                if c and c not in cs and len(c) < 30:
                    cs.append(c)
            cand_sets.append((cs[:60], set(own), set(mine)))

        texts = sorted({c for cs, _, _ in cand_sets for c in cs})
        prompts = [f"a photo of {p}" for p in NATURAL_PROMPTS + ARTIFICIAL_PROMPTS]
        name_texts = [f"a photo of a {c}" for c in texts]
        ie, te = self.embed(masked + context, name_texts + prompts)
        n = len(objs)
        img_e = ie[:n] * 0.7 + ie[n:2 * n] * 0.3
        img_e /= np.linalg.norm(img_e, axis=1, keepdims=True)
        name_e = te[:len(texts)]
        prm_e = te[len(texts):]
        idx = {c: i for i, c in enumerate(texts)}
        scale = float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0
        nn = len(NATURAL_PROMPTS)

        def softmax(x):
            x = x - x.max()
            e = np.exp(x)
            return e / e.sum()

        for k, (o, (cs, own, mine)) in enumerate(zip(objs, cand_sets)):
            # ② 名前を選ぶ（その物体の切り抜きを見て言われた言葉・検出名を少し優先）
            sims = np.array([img_e[k] @ name_e[idx[c]] for c in cs]) * scale
            bonus = np.array([1.0 if c in own else (0.7 if c in mine else -0.5) for c in cs])
            p = softmax(sims + bonus)
            order = np.argsort(-p)
            own0 = strip_score(o["label"])
            p_own = max(float(p[cs.index(c)]) for c in own if c in cs)
            best = cs[order[0]]
            strong = (p[order[0]] >= 0.5 and p[order[0]] >= 2 * p_own) \
                or (best in mine and p[order[0]] >= 0.3 and p[order[0]] >= 1.5 * p_own) \
                or (p_own < 0.05 and p[order[0]] >= 0.3)
            if best in own or strong:
                name = best                       # 別の名前の方がはっきり合う、または検出名のどれか
            else:
                name = own0                       # 迷うときは検出したときの名前のまま
                order = np.array([cs.index(own0)] + [i for i in order if cs[i] != own0])
            o["detected_label"] = o["label"]
            o["label"] = name
            o["name"] = name
            o["name_ja"] = JA.get(name, JA.get(name.split()[-1], name))
            o["name_score"] = round(float(p[cs.index(name)]) * 100)
            o["name_candidates"] = [f"{cs[i]}（{round(float(p[i]) * 100)}%）" for i in order[:4]]
            o["region_description"] = crop_caps[k]

            # ③ 自然物か人工物か：画像の見た目 と 名前の意味 の両方で
            pi = softmax((prm_e @ img_e[k]) * scale)
            p_img = float(pi[:nn].sum())
            pt = softmax((prm_e @ name_e[idx[name]]) * 50.0)
            p_txt = float(pt[:nn].sum())
            p_nat = 0.4 * p_img + 0.6 * p_txt
            top_img = (NATURAL_PROMPTS + ARTIFICIAL_PROMPTS)[int(np.argmax(pi))]
            cat = "natural" if p_nat >= 0.6 else ("artificial" if p_nat <= 0.4 else "undecided")
            reasons = [f"見た目は「{top_img}」に近い（自然物らしさ {round(p_img * 100)}%）",
                       f"名前「{name}」の意味から（自然物らしさ {round(p_txt * 100)}%）"]

            # ④ 確認
            if abs(p_img - p_txt) >= 0.5:
                cat = "undecided"; reasons.append("見た目と名前で判断が分かれたため未判定")
            if o["area_ratio"] < 0.03:
                cat = "undecided"; reasons.append("小さすぎるため未判定")
            if o.get("mask_score", 100) < 70:
                cat = "undecided"; reasons.append("輪郭が不確かなため未判定")
            o["category"] = cat
            o["category_ja"] = CAT_JA[cat]
            o["natural_score"] = round(p_nat * 100)
            if o.get("_judged_on") == "visible":
                reasons.append("中の部品に隠れていない部分（縁など）で判断した")
            o["reasons"] = reasons

        # まとまり：中の部品の分類と合わせて確かめる
        by_id = {o["id"]: o for o in objs}
        for o in objs:
            if o.get("role") != "group" or not o.get("parts"):
                continue
            cats = {by_id[i]["category"] for i in o["parts"] if i in by_id and by_id[i]["category"] != "undecided"}
            o["parts_categories"] = sorted(CAT_JA[c] for c in cats)
            if len(cats) == 2:
                o["category"], o["category_ja"] = "undecided", CAT_JA["undecided"]
                o["reasons"].append("自然物と人工物が混ざったまとまりのため未判定（部品ごとに分類済み）")
            elif len(cats) == 1 and o["category"] == "undecided":
                c = cats.pop()
                o["category"], o["category_ja"] = c, CAT_JA[c]
                o["reasons"].append("中の部品がすべて同じ分類だったため、それに合わせた")
        out = {"timing": {"classify_s": round(time.time() - t0, 1)}, "model": self.info}
        if getattr(self, "region_error", None):
            out["region_error"] = self.region_error
        return out
