"""小规模数值自检。运行 python -B -m unittest -v test_numerics，无需加载模型文件。"""
import math
import unittest

import numpy as np

from clip import CLIP
from image_encoder import ImageEncoder, MultiHeadAttention
from text_encoder import TextEncoder


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        # 只测试打分与损失，跳过读取权重的构造函数。
        self.model = CLIP.__new__(CLIP)
        self.model.weights = {'logit_scale': 0.0}

    def test_rectangular_similarity(self):
        texts = np.array([[0., 1.], [1., 0.], [-0.6, 0.8]])
        scores = self.model.similarity(np.eye(2), texts)
        np.testing.assert_allclose(scores, [[0, 1, -0.6], [1, 0, 0.8]])

    def test_stable_ranking(self):
        order = self.model.rank([-0.5, 0.6, 0.6, -0.1])
        np.testing.assert_array_equal(order, [1, 2, 3, 0])

    def test_asymmetric_batch_loss(self):
        # 缩放后两行分别为 [ln 3, ln 3]、[0, 0]。
        # 按行看，正确概率均为 1/2。按列看，分别为 3/4、1/4。
        self.model.weights['logit_scale'] = math.log(math.log(3))
        loss = self.model.contrastive_loss(np.eye(2), np.array([[1., 0.], [1., 0.]]))
        expected = (2 * math.log(2) + math.log(4 / 3) + math.log(4)) / 4
        self.assertAlmostEqual(loss, expected)

    def test_extreme_logits(self):
        # 正确配对得 0，错误配对得 1000。直接计算 exp(1000) 会溢出。
        self.model.weights['logit_scale'] = math.log(1000)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            loss = self.model.contrastive_loss(np.eye(2), np.eye(2)[::-1])
        self.assertAlmostEqual(loss, 1000)


class EncoderTests(unittest.TestCase):
    def test_patch_order(self):
        images = np.arange(2 * 3 * 224 * 224, dtype=np.int32).reshape(2, 3, 224, 224)
        patches = ImageEncoder.__new__(ImageEncoder).patchify(images)
        self.assertEqual(patches.shape, (2, 49, 3072))
        # 用逐块切片核对网格顺序及块内的通道、行、列顺序。
        for index in range(49):
            y, x = (v * 32 for v in divmod(index, 7))
            expected = images[:, :, y:y + 32, x:x + 32].reshape(2, -1)
            np.testing.assert_array_equal(patches[:, index], expected)

    def test_causal_and_full_attention(self):
        # 两个头中 Q、K 都恒为 10，V 等于输入。可见位置分数均为 800。
        width = 128
        identity = np.eye(width)
        weights = {
            'a.in_proj_weight': np.vstack([np.zeros((2 * width, width)), identity]),
            'a.in_proj_bias': np.repeat([10., 10., 0.], width),
            'a.out_proj.weight': identity,
            'a.out_proj.bias': np.zeros(width),
        }
        attention = MultiHeadAttention(weights, 'a', heads=2)
        x = np.arange(3 * width, dtype=float).reshape(1, 3, width)
        # 文本每个位置只取前缀均值，图片每个位置都取全序列均值。
        prefix = np.cumsum(x, axis=1) / np.arange(1, 4)[None, :, None]
        full = np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape)
        with np.errstate(over='raise', invalid='raise'):
            np.testing.assert_allclose(attention(x, causal=True), prefix)
            np.testing.assert_allclose(attention(x, causal=False), full)

    def test_first_eot_per_sample(self):
        # 两条样本的首个 EOT 位置不同，第一条另有重复 EOT。
        tokens = np.array([[49406, 49407, 49407, 0], [49406, 7, 49407, 0]])
        states = np.array([
            [[0., 0.], [1., 0.], [-1., 0.], [0., 0.]],
            [[0., 0.], [0., -1.], [0., 1.], [0., 0.]],
        ])

        def check_block(x, causal=False):
            self.assertTrue(causal)
            return x

        encoder = TextEncoder.__new__(TextEncoder)
        encoder.embed = lambda _: states
        encoder.blocks = [check_block] * 12
        encoder.post_norm = lambda x: x
        encoder.projection = np.array([[3., 4.], [0., 2.]])
        np.testing.assert_allclose(encoder(tokens), [[0.6, 0.8], [0., 1.]])


if __name__ == '__main__':
    unittest.main()
