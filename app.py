"""本地演示服务。python -B app.py 后访问 http://127.0.0.1:8765/ 。"""
import argparse
import base64
from contextlib import asynccontextmanager
from io import BytesIO
from threading import Lock
from typing import Optional

from gallery import CLIP, LIBRARIES, ROOT, open_galleries
from charts import score_chart

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
import uvicorn

LIMIT = 8 * 1024 * 1024
lock = Lock()


@asynccontextmanager
async def lifespan(app):
    # 一个进程只加载一次参数，首次启动或源文件改变时才需要重算图库。
    app.state.model = CLIP()
    app.state.db = open_galleries(app.state.model)
    yield


app = FastAPI(title="本地图文检索", lifespan=lifespan)


def library(name):
    if name not in app.state.db:
        raise HTTPException(404, "图库不存在。")
    return app.state.db[name]


def check_id(db, row_id):
    if not 1 <= row_id <= len(db.rows):
        raise HTTPException(404, "图片行号超出范围。")


def read_image(upload):
    # 只读取上传内容，不把用户提供的文件名当作服务器文件路径。
    blob = upload.file.read(LIMIT+1)
    if len(blob) > LIMIT:
        raise HTTPException(413, "图片不能超过 8 MiB。")
    try:
        with Image.open(BytesIO(blob), formats=["JPEG", "PNG", "WEBP"]) as image:
            w, h = image.size
            if w*h > 20_000_000 or max(w, h) > 40*min(w, h):
                raise HTTPException(413, "图片超过 2000 万像素或长宽比超过 40∶1。")
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "无法读取图片，请选择有效的 JPEG、PNG 或 WebP。") from exc
    return BytesIO(blob)


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/galleries")
def galleries():
    return {"galleries": [
        dict(id=name, name=LIBRARIES[name], count=len(db.rows),
             rows=[db.public_row(i) for i in range(len(db.rows))])
        for name, db in app.state.db.items()
    ]}


@app.get("/images/{name}/{row_id}")
def get_image(name: str, row_id: int):
    db = library(name)
    check_id(db, row_id)
    return FileResponse(db.paths[row_id-1])


@app.post("/api/search")
def search(gallery: str = Form("demo"), k: int = Form(3, ge=1),
           text: Optional[str] = Form(None, max_length=512),
           image: Optional[UploadFile] = File(None), row_id: Optional[int] = Form(None)):
    db = library(gallery)
    text = (text or "").strip() or None
    if sum(item is not None for item in (text, image, row_id)) != 1:
        raise HTTPException(400, "请提供一段文字、一张图片或一个图库行号。")
    if row_id is not None:
        check_id(db, row_id)
    # NumPy 在同步工作线程上运行。串行使用模型和 Matplotlib，限制峰值内存。
    with lock:
        stream = read_image(image) if image is not None else None
        model = app.state.model
        scores = db.search(model, text=text, image=stream, row_id=row_id)
        order = model.rank(scores)
        png = score_chart(scores, order[0])
    results = [dict(db.public_row(int(i)), score=float(scores[i])) for i in order[:k]]
    return dict(direction="text_to_image" if text else "image_to_text",
                results=results, scores=scores.tolist(),
                chart="data:image/png;base64," + base64.b64encode(png).decode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动本地检索网页")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="服务就绪后打开浏览器")
    args = parser.parse_args()
    if args.open:
        import socket
        import threading
        import time
        import webbrowser

        def show_page():
            for _ in range(600):
                try:
                    with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                        webbrowser.open(f"http://127.0.0.1:{args.port}/")
                    return
                except OSError:
                    time.sleep(.5)

        threading.Thread(target=show_page, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
