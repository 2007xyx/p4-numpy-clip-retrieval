"""HTTP 接口集成测试，运行前安装 requirements-web.txt 和 httpx。"""
import base64
from io import BytesIO
import unittest

from app import app, ROOT
from fastapi.testclient import TestClient
from PIL import Image


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def search(self, **kwargs):
        response = self.client.post("/api/search", **kwargs)
        self.assertEqual(response.status_code, 200, response.text[:90])
        data = response.json()
        scores = data["scores"]
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        self.assertEqual([r["id"] for r in data["results"]],
                         [i+1 for i in order[:len(data["results"])]])
        with Image.open(BytesIO(base64.b64decode(data["chart"].split(",")[1]))) as chart:
            self.assertEqual(chart.format, "PNG")
            chart.verify()
        return data

    def test_gallery(self):
        self.assertIn("图文检索", self.client.get("/").text)
        albums = self.client.get("/api/galleries").json()["galleries"]
        self.assertEqual([a["id"] for a in albums], ["demo", "custom"])
        for album in albums:
            for row in album["rows"]:
                self.assertTrue(self.client.get(row["image"]).headers["content-type"].startswith("image/"))

    def test_panda_text(self):
        data = self.search(data={"text": "a panda", "k": 3})
        self.assertEqual(data["direction"], "text_to_image")
        self.assertEqual([r["id"] for r in data["results"]], [8, 5, 7])
        self.assertAlmostEqual(data["scores"][7], 0.713, delta=0.001)

    def test_uploaded_image(self):
        image = self.client.get("/images/demo/8").content
        data = self.search(files={"image": ("panda.jpg", image, "image/jpeg")}, data={"k": 5})
        self.assertEqual(data["direction"], "image_to_text")
        self.assertEqual(len(data["results"]), 5)
        self.assertEqual([r["id"] for r in data["results"][:3]], [8, 2, 10])
        self.assertIn("Chengdu", data["results"][0]["caption"])
        same = self.search(data={"row_id": 8, "k": 1})
        self.assertAlmostEqual(data["scores"][7], same["scores"][7], places=5)

    def test_other_gallery(self):
        result = self.search(data={"gallery": "custom", "text": "a cup of coffee", "k": 1})
        self.assertEqual(result["results"][0]["id"], 1)

    def test_reject_invalid_queries(self):
        self.assertEqual(self.client.get("/images/demo/0").status_code, 404)
        post = self.client.post
        for form in ({"text": " "}, {"row_id": 11}, {"text": "abc", "row_id": 1},
                     {"text": "a", "gallery": "unknown"}, {"text": "a", "k": 0}):
            self.assertIn(post("/api/search", data=form).status_code, (400, 404, 422))
        invalid = {"image": ("x.png", b"bad file", "image/png")}
        self.assertEqual(post("/api/search", files=invalid).status_code, 400)


if __name__ == "__main__":
    unittest.main()
