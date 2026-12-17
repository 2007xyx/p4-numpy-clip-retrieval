"""按相同行序存放原图、英文描述及对应的两组 512 维向量。"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
from PIL import __version__ as pillow_version

from clip import CLIP

ROOT = Path(__file__).resolve().parent
LIBRARIES = {"demo": "课程示例", "custom": "自建图库"}


def digest(paths):
    """分块计算内容摘要，不必把 613 MB 的权重再次整个读进内存。"""
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode("utf-8"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def model_key():
    files = ("openclip.npz", "image_encoder.py", "text_encoder.py", "clip.py",
             "preprocess_image.py", "preprocess_text.py", "gallery.py")
    return digest(ROOT / f for f in files) + np.__version__ + pillow_version


class Gallery:
    """网页行号从 1 开始，JSON 列表和 NumPy 特征矩阵从 0 开始。"""

    def __init__(self, name, model, key, rebuild=False):
        self.name = name
        base = ROOT / (name + "_data")
        source = base / ("cases.json" if name == "demo" else "records.json")
        records = json.loads(source.read_text(encoding="utf-8"))
        self.rows = records["gallery"] if name == "demo" else records
        if not self.rows:
            raise ValueError(f"{source.name} 中缺少图文对")
        self.paths, self.texts = [], []
        for row in self.rows:
            path = (base / row["image"]).resolve()
            if not path.is_relative_to((base / "images").resolve()) or not path.is_file():
                raise ValueError(f"请检查 {source.name} 中的图片路径")
            self.paths.append(path)
            self.texts.append(row["text"] if name == "demo" else
                              (row["caption"] + " " + row["headline"]).strip())

        # 对图库顺序、图像内容、配文、实现或模型参数的改动均会使旧索引失效。
        key += digest([source, *self.paths])
        self.index = ROOT / "indexes" / (name + ".npz")
        if not rebuild and self._load(key):
            return
        print(f"正在编码 {LIBRARIES[name]}（{len(self.rows)} 对）……", flush=True)
        self.images = np.vstack([model.encode_image(path) for path in self.paths])
        self.captions = np.vstack([model.encode_text(self.texts[i:i+5])
                                   for i in range(0, len(self.rows), 5)])
        self.index.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=self.index.parent, delete=False) as f:
            np.savez(f, key=key, img_feature=self.images, text_feature=self.captions)
        Path(f.name).replace(self.index)

    def _load(self, key):
        from zipfile import BadZipFile
        try:
            with np.load(self.index, allow_pickle=False) as data:
                if str(data["key"]) != key:
                    return False
                features = data["img_feature"], data["text_feature"]
                for matrix in features:
                    if matrix.shape != (len(self.rows), 512):
                        return False
                    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
                        return False
                self.images, self.captions = features
                return True
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return False

    def public_row(self, index):
        row = self.rows[index]
        return dict(id=index+1, image=f"/images/{self.name}/{index+1}",
                    caption=row["caption"], headline=row["headline"])

    def search(self, model, *, text=None, image=None, row_id=None):
        """上传图片使用内存流。图库内反查则直接取出已算好的向量。"""
        if text is not None:
            q = model.encode_text(text)
            return model.similarity(self.images, q)[:, 0]
        q = model.encode_image(image) if image is not None else self.images[[row_id-1]]
        return model.similarity(q, self.captions)[0]


def open_galleries(model, rebuild=False):
    key = model_key()
    return {name: Gallery(name, model, key, rebuild) for name in LIBRARIES}


if __name__ == "__main__":
    for gallery in open_galleries(CLIP(), rebuild=True).values():
        print(gallery.index.name, gallery.images.shape, gallery.captions.shape)
