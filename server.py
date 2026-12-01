"""PICFORM ローカルサーバー（FastAPI）

いまの段階：第6段階（画面の配信・画像の受け取り・物体の検出・物体ごとの輪郭・名前の直しと自然物／人工物の分類）
PICFORMの絵作り（クレヨン・グラフィック）とつなぐのは第7段階です。
モデルはサーバー起動後に裏で読み込みます（読み込み中に解析を頼まれたら、読み込み終わりまで待ちます）。
起動： start_picform.command をダブルクリック（または python server.py）
"""
import io
import json
import re
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
HOST, PORT = "127.0.0.1", 8000


def pick_device() -> str:
    """MPS → CUDA → CPU の順に、実際に計算できるものを選ぶ"""
    if torch.backends.mps.is_available():
        try:
            x = torch.ones(2, 2, device="mps")
            if (x @ x).sum().item() == 8:
                return "mps"
        except Exception:
            pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = pick_device()
STAGE = 6
MODELS = {
    "detector": "読み込み待ち",
    "segmenter": "読み込み待ち",
    "classifier": "読み込み待ち",
}
_engine = {"det": None, "seg": None, "cls": None, "error": None}
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def get_engine():
    """モデルを1回だけ読み込む（複数の依頼が同時に来ても二重に読み込まない）"""
    with _load_lock:
        if _engine["det"] is None and _engine["error"] is None:
            try:
                from detector import Detector
                from segmenter import Segmenter
                from classifier import Classifier
                MODELS["detector"] = MODELS["segmenter"] = MODELS["classifier"] = "読み込み中"
                det, seg, cls = Detector(DEVICE), Segmenter(DEVICE), Classifier(DEVICE)
                det.load(log=lambda m: print("  " + m))
                seg.load(log=lambda m: print("  " + m))
                cls.load(log=lambda m: print("  " + m))
                _engine["det"], _engine["seg"], _engine["cls"] = det, seg, cls
                MODELS["classifier"] = cls.info
                MODELS["detector"] = "Florence-2: " + det.info["florence"] + " ／ Grounding DINO: " + det.info["gdino"]
                MODELS["segmenter"] = seg.info
                print("モデルの準備ができました。")
            except Exception as e:
                _engine["error"] = f"{type(e).__name__}: {e}"
                MODELS["detector"] = MODELS["segmenter"] = MODELS["classifier"] = "読み込みに失敗: " + _engine["error"][:300]
                print("モデルの読み込みに失敗しました:", _engine["error"])
    if _engine["error"]:
        raise HTTPException(status_code=500, detail="モデルを読み込めませんでした: " + _engine["error"][:300])
    return _engine["det"], _engine["seg"], _engine["cls"]

app = FastAPI(title="PICFORM local")


def result_dir(rid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", rid):
        raise HTTPException(status_code=400, detail="IDの形式が正しくありません")
    d = RESULTS / rid
    if not d.is_dir():
        raise HTTPException(status_code=404, detail="その結果は見つかりません")
    return d


@app.get("/")
def index():
    page = WEB / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="web/index.html がありません")
    return FileResponse(page, media_type="text/html", headers={"Cache-Control": "no-store"})   # いつも最新の画面を読み込ませる


@app.get("/health")
def health():
    return {
        "status": "ok",
        "stage": STAGE,
        "device": DEVICE,
        "ready": _engine["det"] is not None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "models": MODELS,
    }


@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="画像が空です")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail=f"画像として読めません（{file.filename}）。JPGかPNGで送ってください")
    rid = uuid.uuid4().hex[:12]
    d = RESULTS / rid
    d.mkdir()
    img.save(d / "input.jpg", quality=95)
    det, seg, cls = get_engine()
    from segmenter import save_masks, public
    with _run_lock:                      # 計算は1枚ずつ
        t = time.time()
        r = det.detect(img)
        s = seg.segment(img, r["objects"])
        c = cls.classify(img, s["objects"], r["caption"], det)
        save_masks(s["objects"], d, img)
    objs = public(s["objects"])
    for o in objs:
        o["mask_url"] = f"/mask/{rid}?obj={o['id']}"
        o["visible_mask_url"] = f"/mask/{rid}?obj={o['id']}&visible=1"
        o["cutout_url"] = f"/cutout/{rid}?obj={o['id']}"
    result = {
        "id": rid,
        "received": True,
        "filename": file.filename,
        "width": img.width,
        "height": img.height,
        "device": DEVICE,
        "stage": STAGE,
        "caption": r["caption"],
        "objects": objs,
        "merged": s["merged"],
        "counts": {k: sum(1 for o in objs if o.get("category") == k) for k in ("natural", "artificial", "undecided")},
        "timing": {**r["timing"], **s["timing"], **c["timing"], "total_s": round(time.time() - t, 1)},
        "models": {**r["models"], "segmenter": s["model"], "classifier": c["model"]},
        "note": "第6段階：検出・輪郭・名前の直し・自然物／人工物／未判定の分類まで。絵作りとつなぐのは第7段階です。",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


@app.get("/results/{rid}")
def results(rid: str):
    d = result_dir(rid)
    return json.loads((d / "result.json").read_text(encoding="utf-8"))


@app.get("/mask/{rid}")
def mask(rid: str, obj: int = 0, visible: int = 0):
    """白＝物体、黒＝それ以外のPNG。visible=1 で「手前の物に隠れていない部分」だけ"""
    d = result_dir(rid)
    p = d / "masks" / (f"{obj}_visible.png" if visible else f"{obj}.png")
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"番号{obj}のマスクはありません")
    return FileResponse(p, media_type="image/png")


@app.get("/view/{rid}")
def view(rid: str):
    """結果を目で確かめるページ：物体ごとのマスクと切り抜き"""
    from fastapi.responses import HTMLResponse
    import html as H
    d = result_dir(rid)
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    cards = []
    for o in r.get("objects", []):
        other = "、".join(o.get("other_labels", []))
        ov = "、".join(f"{x['label']}が{'上' if x['relation'].startswith('上') else '下'}" for x in o.get("overlaps", [])[:4])
        cards.append(f"""<div class=c><div class=imgs>
<img src="/cutout/{rid}?obj={o['id']}" class=chk><img src="/mask/{rid}?obj={o['id']}"><img src="/mask/{rid}?obj={o['id']}&visible=1"></div>
<span class="cat {o.get('category', 'undecided')}">{o.get('category_ja', '')}</span> <b>#{o['id']} {H.escape(o.get('name_ja', o['label']))}</b>（{H.escape(o['label'])}）{'・まとまり' if o.get('role') == 'group' else ''}<br>
<small>検出時の名前: {H.escape(o.get('detected_label', o['label']))} ／ 候補: {H.escape('、'.join(o.get('name_candidates', [])[:3]))}</small><br>
検出 {o['score']}% ・ 輪郭 {o['mask_score']}% ・ 画像の {o['area_ratio']}% ・ 見えている {o['visible_ratio']}%
{'<br>同じ物の別名: ' + H.escape(other) if other else ''}{'<br>重なり: ' + H.escape(ov) if ov else ''}
<br><small>{H.escape(' ／ '.join(o.get('reasons', [])))}</small></div>""")
    page = f"""<!doctype html><meta charset=utf-8><title>PICFORM 解析結果 {rid}</title>
<style>body{{font:14px/1.6 'Zen Maru Gothic',system-ui,sans-serif;background:#f4fbf8;color:#234;margin:24px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}}.c{{background:#fff;border:2px solid #9fd8c8;border-radius:14px;padding:10px}}
.imgs{{display:flex;gap:6px;margin-bottom:6px}}.imgs img{{width:100px;height:100px;object-fit:contain;background:#222;border-radius:6px}}
.cat{{display:inline-block;border-radius:999px;padding:0 10px;font-size:12px;color:#fff}}.natural{{background:#4f9d5b}}.artificial{{background:#4a6fb5}}.undecided{{background:#999}}
.chk{{background:repeating-conic-gradient(#ddd 0 25%,#fff 0 50%) 0 0/16px 16px!important}}</style>
<h1>解析結果（{len(r.get('objects', []))}個：自然物 {r.get('counts', {}).get('natural', 0)}・人工物 {r.get('counts', {}).get('artificial', 0)}・未判定 {r.get('counts', {}).get('undecided', 0)}）</h1><p>{H.escape(r.get('caption', ''))}</p>
<p>各カードの画像：左＝切り抜き、中＝輪郭全体のマスク、右＝手前の物に隠れていない部分のマスク</p>
<img src="/results/{rid}/input" style="max-width:420px;border-radius:12px"><div class=g>{''.join(cards)}</div>"""
    return HTMLResponse(page)


@app.get("/results/{rid}/input")
def input_image(rid: str):
    return FileResponse(result_dir(rid) / "input.jpg", media_type="image/jpeg")


@app.get("/cutout/{rid}")
def cutout(rid: str, obj: int = 0):
    """物体を切り抜いた透明PNG"""
    d = result_dir(rid)
    p = d / "cutouts" / f"{obj}.png"
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"番号{obj}の切り抜きはありません")
    return FileResponse(p, media_type="image/png")


def _safe_preload():
    try:
        print("モデルを読み込んでいます（1分ほどかかります）…")
        get_engine()
    except Exception:
        pass


if __name__ == "__main__":
    print(f"PICFORM ローカルサーバー  http://{HOST}:{PORT}  （計算デバイス: {DEVICE}）")
    print("止めるときは、このウィンドウで Control + C を押すか、ウィンドウを閉じてください。")
    threading.Thread(target=_safe_preload, daemon=True).start()
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
