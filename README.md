# P4 · 用 NumPy 实现图文双向检索

输入英文描述找图片，或上传本地图片找已有配文。使用课程微调的 OpenCLIP ViT-B/32 权重，在 CPU 上完成前向计算，无需 PyTorch、GPU 或外部推理服务。

## 准备文件

- **完整项目包**已经包含 `openclip.npz`、`data.csv` 和 `demo_data/`，解压后可直接进入项目目录。
- **GitHub 精简版**不含课程权重、原始 CSV、示例图和参考文件。在项目目录执行下列命令，把引号里的路径换成课程原 ZIP 所在位置。脚本按清单提取这三部分并逐个验证 SHA-256，跳过已有文件，不覆盖已完成的模型代码。

```bash
python -B restore_course.py "../project4-学生版.zip"
```

也可把原学生包解压后，只复制上述两个文件和一个目录到 `clip.py` 旁。必须使用 P4 完整权重。P1 的权重缺少文本编码器。根目录 CSV 只提供 20,000 条记录，课程包内可直接检索的图片有 10 张。

## 快速验证

核心代码只需要 Python 3.9+、NumPy 和 Pillow。建议在独立的 Python 环境中运行。若只做基础作业，可跳过网页依赖。

```bash
python -m pip install -r requirements.txt
python -B -m unittest -v test_numerics
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

- `test.py --check` 从原图和原文重新计算两组向量，检查分词编号及教师 FP32 参考，最后执行 5 个文搜图与 5 个图搜文案例。不会使用网页索引替代模型计算。
- `python -B test.py --interactive` 支持多次输入文字和图片路径，输入 `q` 退出。命令末尾可以加 `--output my_results`，导出最佳匹配的图片、文字和 JSON。
- 初次加载需要读取约 613 MB 权重并编码图片，耗时取决于 CPU。一次只运行一个服务进程即可。无数据文件时仍可单独运行 7 个数值单测。

## 打开检索网页

Windows 用户可双击 `run_web.cmd`。它先检查 Python 环境，缺少网页依赖时会在项目中建立 `.web-venv` 并联网安装，然后打开浏览器。也可手动执行下列命令。

```bash
python -m pip install -r requirements-web.txt
python -B app.py --open
```

访问 [本地检索网页](http://127.0.0.1:8765/)。仅监听本机，按 Ctrl+C 退出。如端口占用，可改用 `python -B app.py --port 8766 --open`。

1. 在“课程示例”输入 `a panda`，选择 Top 3。照片按分数排序，柱状图按原始行号排列，深绿色表示最高分。
2. 点击第 08 行缩略图反查配文，或切换到“以图搜文”上传同一张照片，查看已有配文和标题。支持 JPEG、PNG 和 WebP，文件限 8 MiB、2000 万像素、长宽比不超过 40∶1。应用不保存上传文件，也不会把它发到第三方服务。
3. 在“以文搜图”下切换至“自建图库”，试试 `a cup of coffee`。点击结果可查看原图，右下方图库支持反查，分数图可下载为 PNG。

## 复现实验

```bash
python -B gallery.py
python -B evaluate.py
python -m pip install httpx
python -B -m unittest -v test_web
```

`gallery.py` 强制重算 `indexes/` 中的索引。平时只需启动网页，缺失的索引会自动生成。程序根据模型、编码代码、图库记录和图片内容检查旧索引。`evaluate.py` 在 `results/` 生成分数图和 `metrics.json`，其中 `scores` 保留行序，`rows` 按分数降序列出从 1 开始的行号。双向评估时，每行描述与同一行照片配对，正确候选的名次记录在 `ranks`。

| 实验 | 实测结果 |
| --- | --- |
| 原版 `--check` | FP32 参考通过，精选案例 10/10，对称损失约 1.2922 × 10⁻⁵ |
| 课程库文字 `a panda` | 第 08、05、07 行，0.713、0.552、0.542 |
| 课程库图片 08 | 第 08、02、10 行，0.812、0.587、0.582 |
| 自建库 `a cup of coffee` | 第 01 行，0.752 |
| 自建库 10 条完整文本、10 张照片、10 个独立短语 | 三组查询各有 10 个首位命中 |
| 数值与网页测试 | 7 项数值测试和 5 项接口测试均通过 |

两个图库各有 10 张图片，互相独立。结果只适用于给定的小样本。检索总会返回图库中的候选。示例 `a dog playing on the beach` 在没有海滩小狗的课程库中仍把熊猫排第一，分数 0.560。余弦相似度不能直接当作置信概率。

实测环境为 Windows、Python 3.14.4、NumPy 2.2.6、Pillow 12.0.0、Matplotlib 3.10.8、FastAPI 0.168.1、Uvicorn 0.58.0、python-multipart 0.0.35 和 httpx 0.28.1。不同 BLAS 实现可能让末位数值略有不同。

## 代码与调试

| 位置 | 本次实现及检查 |
| --- | --- |
| `image_encoder.py` | TODO-01 至 06，共 34 步。将图像变换为 49 个 3072 维图块，投影并添加 CLS 后为 50 × 768，12 层编码后输出 512 维单位向量。逐块对照原图切片，检查块内通道顺序。 |
| `text_encoder.py` | TODO-07，共 4 步。每行 77 个 token，宽度 512，因果注意力禁止读取后文。用同一行出现两次 EOT 的输入，验证只读取第一处。 |
| `clip.py` | TODO-08 与 09，共 7 步。用矩阵乘法求余弦分数。对成对样本按行与按列求交叉熵并平均。用不对称样例和 1000 的极端分差验证计算。 |
| `gallery.py`、`app.py`、`charts.py`、`web/index.html` | JSON 存储图片路径、配文与标题，NPZ 存放同一行序的图像与文本特征。FastAPI 接收查询，Matplotlib 生成分数图。 |
| `test_numerics.py`、`test_web.py`、`evaluate.py` | 小数组测试、真实模型接口测试及单独的排名评估。 |

课程的 `test.py`、预处理、`helpers.py`、权重和参考数据均保持原样。保留原 Step 注释便于核对 9 组实现。完整包中的 `README-starter.md`、`CHECKS.json`、`SOURCE-MANIFEST.json` 记载原学生版状态。完成后的检查记录位于 `results/`。

## 数据来源与扩展

课程案例保留原 caption 与 headline，图片出处见 `demo_data/cases.json`。自建图库采用 scikit-image 0.26.0 随包示例图片，英文配文和标题另行编写；每张图的来源及署名见 [records.json](custom_data/records.json)。资料说明见 [scikit-image 样例库](https://scikit-image.org/docs/stable/api/skimage.data.html)。无需安装 scikit-image。

如要扩展自建库，可将本地图片放入 `custom_data/images/`，按原格式在 JSON 列表中增加 `image`、`caption`、`headline` 和来源 `credit`，重启服务。若改变行序或样本数，请同步调整 `evaluate.py` 中按行定义的短语表，再与自己的标注比较。
