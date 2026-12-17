"""复现实验并导出行分数、双向排名和短查询结果，不用参考向量参与检索。"""
import json
import platform

from gallery import CLIP, ROOT, open_galleries
from charts import score_chart

import numpy as np
import PIL

OUT = ROOT / "results"
# 每个独立短语的目标行依次为 01 到 10，按图片主体预先定义。
PROMPTS = ["a cup of coffee", "a tabby cat", "an astronaut", "a rocket on a launch pad",
           "old coins", "a photographer", "a black horse", "a brick wall",
           "grass", "galaxies in space"]


def summarize(model, scores):
    """矩阵第 i 行是第 i 个查询，预期答案是第 i 列。"""
    orders = [model.rank(row).tolist() for row in scores]
    ranks = [order.index(i)+1 for i, order in enumerate(orders)]
    return dict(top1=ranks.count(1), top3=sum(r <= 3 for r in ranks),
                ranks=ranks, predicted_rows=[row[0]+1 for row in orders],
                scores=scores.tolist())


def main():
    OUT.mkdir(exist_ok=True)
    model = CLIP()
    galleries = open_galleries(model)
    demo, custom = galleries["demo"], galleries["custom"]
    result = dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                  loss=model.contrastive_loss(demo.images, demo.captions))
    with np.load(ROOT / "demo_data/reference.npz", allow_pickle=False) as ref:
        result["max_abs_image_error"] = float(abs(demo.images-ref["image_embeddings"]).max())
        result["max_abs_text_error"] = float(abs(demo.captions-ref["text_embeddings"]).max())
    for name, gallery in galleries.items():
        sims = model.similarity(gallery.images, gallery.captions)
        result[name] = dict(image_to_text=summarize(model, sims),
                            text_to_image=summarize(model, sims.T))
    if len(custom.rows) == len(PROMPTS):
        short = model.similarity(custom.images, model.encode_text(PROMPTS)).T
        result["short_queries"] = dict(prompts=PROMPTS, **summarize(model, short))
    for label, scores in (
        ("panda_text", demo.search(model, text="a panda")),
        ("panda_image", demo.search(model, row_id=8)),
        ("coffee_text", custom.search(model, text="a cup of coffee")),
        ("absent_dog", demo.search(model, text="a dog playing on the beach")),
    ):
        order = model.rank(scores)
        result[label] = dict(rows=(order+1).tolist(), scores=scores.tolist())
        (OUT / (label+".png")).write_bytes(score_chart(scores, order[0]))
        print(label, [(int(i)+1, round(float(scores[i]), 4)) for i in order[:3]])
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name in ("demo", "custom"):
        for direction, info in result[name].items():
            print(name, direction, "Top-1", info["top1"], "Top-3", info["top3"])
    if "short_queries" in result:
        print("Short queries, target ranks:", result["short_queries"]["ranks"])


if __name__ == "__main__":
    main()
