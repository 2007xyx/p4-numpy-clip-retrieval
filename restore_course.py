"""从课程原 ZIP 补齐权重、CSV 和 demo_data 目录。跳过所有已有文件。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    h = sha256()
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        path = Path(temp.name)
        try:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                h.update(block)
                temp.write(block)
            if h.hexdigest() != expected:
                raise ValueError(f"校验失败，请使用本项目对应的学生版 ZIP：{target.name}")
        except BaseException:
            temp.close()
            path.unlink(missing_ok=True)
            raise
    path.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="课程原始 project4-学生版.zip 的路径")
    args = parser.parse_args()
    hashes = json.loads((ROOT / "course_hashes.json").read_text(encoding="utf-8"))
    with ZipFile(args.zip_path) as archive:
        for name, expected in hashes.items():
            target = ROOT / name
            if target.exists():
                print("保留已有文件", name)
                continue
            with archive.open("project4-multimodal-student/" + name) as src:
                copy_verified(src, target, expected)
            print("已校验并还原", name)
    print("现在可运行 python -B test.py --check")


if __name__ == "__main__":
    main()
