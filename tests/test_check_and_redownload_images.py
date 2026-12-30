import io
import unittest

import numpy as np
from PIL import Image

import check_and_redownload_images as c


def png(rgba, size=(768, 768)):
    buf = io.BytesIO()
    Image.fromarray(np.broadcast_to(np.array(rgba, dtype=np.uint8), (size[1], size[0], 4)).copy()).save(buf, "PNG")
    return buf.getvalue()


class PixelStatsTest(unittest.TestCase):
    def test_good_tile(self):
        px = c.pixel_stats(png([80, 100, 60, 255]))
        self.assertFalse(px["corrupt"] or px["wrong_size"])
        self.assertEqual(px["missing_frac"], 0.0)

    def test_transparent_and_black_are_missing(self):
        data = np.zeros((768, 768, 4), dtype=np.uint8)
        data[:, :384] = [80, 100, 60, 255]          # left half imagery, right half transparent
        buf = io.BytesIO()
        Image.fromarray(data).save(buf, "PNG")
        self.assertAlmostEqual(c.pixel_stats(buf.getvalue())["missing_frac"], 0.5, places=2)

    def test_dark_opaque_water_is_not_missing(self):
        data = np.zeros((768, 768, 4), dtype=np.uint8)
        data[:, :, 3] = 255                       # opaque, near-black deep water
        data[:, :, :3] = 1
        buf = io.BytesIO()
        Image.fromarray(data).save(buf, "PNG")
        self.assertEqual(c.pixel_stats(buf.getvalue())["missing_frac"], 0.0)

    def test_truncated_png_is_corrupt(self):
        self.assertTrue(c.pixel_stats(png([80, 100, 60, 255])[:300])["corrupt"])

    def test_wrong_size(self):
        self.assertTrue(c.pixel_stats(png([80, 100, 60, 255], size=(300, 300)))["wrong_size"])


class JudgeTest(unittest.TestCase):
    ok_px = {"corrupt": False, "wrong_size": False, "missing_frac": 0.0}

    def llm(self, **kw):
        base = {"complete": True, "cloud_cover_fraction": 0.0, "cloud_shadow_fraction": 0.0,
                "image_quality": "clear"}
        return {**base, **kw}

    def test_clear_passes(self):
        self.assertTrue(c.judge(self.ok_px, self.llm(), 0.05, 0.10)["passed"])

    def test_clouds_fail_and_lower_score(self):
        v = c.judge(self.ok_px, self.llm(cloud_cover_fraction=0.4, image_quality="partial_occlusion"), 0.05, 0.10)
        self.assertFalse(v["passed"])
        self.assertIn("clouds", v["reasons"])
        self.assertAlmostEqual(v["score"], 0.6)

    def test_stripes_fail_on_missing_data(self):
        v = c.judge({**self.ok_px, "missing_frac": 0.2}, None, 0.05, 0.10)
        self.assertFalse(v["passed"])
        self.assertIn("missing_data", v["reasons"])

    def test_bad_download_scores_zero(self):
        v = c.judge({"corrupt": True, "wrong_size": False, "missing_frac": 1.0}, None, 0.05, 0.10)
        self.assertIn("bad_download", v["reasons"])
        self.assertEqual(v["score"], 0.0)

    def test_model_incomplete_needs_pixel_evidence(self):
        edge = self.llm(complete=False)
        self.assertTrue(c.judge({**self.ok_px, "missing_frac": 0.03}, edge, 0.10, 0.10)["passed"])
        self.assertFalse(c.judge({**self.ok_px, "missing_frac": 0.07}, edge, 0.10, 0.10)["passed"])

    def test_model_must_answer_to_pass(self):
        self.assertFalse(c.judge(self.ok_px, None, 0.05, 0.10)["passed"])


class WindowTest(unittest.TestCase):
    def test_normal_and_widened(self):
        self.assertEqual(c.window("landsat", 2005, 0), ("2005-06-01", "2005-10-01"))
        self.assertEqual(c.window("landsat", 2005, 1), ("2005-05-01", "2005-11-01"))

    def test_2017_sentinel_starts_at_cutoff(self):
        self.assertEqual(c.window("s2", 2017, 0)[0], "2017-06-23")

    def test_normalise_llm_is_strict(self):
        out = c.normalise_llm({"complete": "true", "cloud_cover_fraction": "0.3", "image_quality": "weird"})
        self.assertTrue(out["complete"])
        self.assertEqual(out["cloud_cover_fraction"], 0.3)
        self.assertEqual(out["image_quality"], "unusable")


if __name__ == "__main__":
    unittest.main()
