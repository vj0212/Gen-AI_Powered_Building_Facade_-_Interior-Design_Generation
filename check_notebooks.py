"""Check the archived notebooks locally without running model code."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent
FILES = ["ControlNet_&_Zero-Shot_Learning.ipynb", "GANs_Facade_Generation.ipynb",
         "Interior_Design_Stable_Diffusion.ipynb"]


class Notebooks(unittest.TestCase):
    def test_sources(self):
        for name in FILES:
            with self.subTest(notebook=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertFalse(re.search(r"hf_[a-zA-Z0-9]{18,}", text), "Remove embedded access tokens")
                doc = json.loads(text)
                self.assertEqual(doc["nbformat"], 4)
                self.assertTrue(any(c["cell_type"] == "code" and c["source"] for c in doc["cells"]))

    def test_example(self):
        cells = json.loads((ROOT / FILES[0]).read_text(encoding="utf-8"))["cells"]
        source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        self.assertIn("cv2.Canny(", source)
        self.assertIn("CLIPModel", source)
        self.assertIn("StableDiffusionControlNetPipeline", source)
        self.assertNotIn("safety_checker=None", source)
        compile("\n".join(x for x in source.splitlines() if not x.startswith("%")), FILES[0], "exec")


if __name__ == "__main__":
    unittest.main()
