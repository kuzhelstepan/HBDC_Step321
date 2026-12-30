import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from sync_river_image_metadata import SCENE_FIELDS, sync_image_metadata


class SyncImageMetadataTest(unittest.TestCase):
    def test_sync_per_site_year_and_repeat_preserves_missing_image(self):
        with tempfile.TemporaryDirectory() as temp:
            original = Path.cwd()
            os.chdir(temp)
            try:
                clean = Path("cleandata")
                clean.mkdir()
                folder = Path("riverdatabase/one")
                folder.mkdir(parents=True)
                (folder / "site.json").write_text(json.dumps({
                    "gfe_id": 1, "other": "keep", "watershed_cde": float("nan")
                }))
                (folder / "tile22.png").write_bytes(b"image")
                (folder / "tile23.png").write_bytes(b"image")

                rivers = pd.DataFrame({"gfe_id": [1, 2], "waterbody": ["one", "two"]})
                rivers.to_parquet(clean / "rivers.parquet")
                for name in ("salmon_clean", "salmon_clean_wide"):
                    pd.DataFrame({"gfe_id": [1, 1, 1, 2], "analysis_yr": [2022, 2023, 2024, 2023]}).to_parquet(
                        clean / f"{name}.parquet"
                    )
                pd.DataFrame([
                    {"gfe_id": 1, "analysis_yr": 2022, "folder": str(folder), "status": "downloaded",
                     "n_images": 1, "dataset_year": 2022},
                    {"gfe_id": 1, "analysis_yr": 2023, "folder": str(folder), "status": "downloaded",
                     "n_images": 1, "dataset_year": 2023},
                    {"gfe_id": 1, "analysis_yr": 2024, "folder": str(folder), "status": "no_cloudfree_scene",
                     "n_images": 0, "dataset_year": 2024},
                ]).to_parquet(clean / "images_metadata.parquet")
                rows = []
                for year in (2022, 2023):
                    scene = {key: None for key in SCENE_FIELDS}
                    scene.update({
                        "gfe_id": 1, "image_path": str(folder / f"tile{year % 100}.png"),
                        "file": f"tile{year % 100}.png", "dataset_year": year,
                        "scene_date": f"{year}-08-01", "tile_size_m": 3000,
                    })
                    rows.append(scene)
                pd.DataFrame(rows).to_parquet(clean / "images_registry.parquet")

                for _ in range(2):
                    result = sync_image_metadata(clean).set_index(["gfe_id", "analysis_yr"])
                    self.assertEqual(len(result), 3)
                    self.assertEqual(result.loc[(1, 2022), "image_length_m"], 3000)
                    self.assertTrue(pd.isna(result.loc[(1, 2024), "image_width_m"]))

                    salmon = pd.read_parquet(clean / "salmon_clean.parquet")
                    self.assertEqual(len(salmon), 4)
                    by_year = salmon.set_index(["gfe_id", "analysis_yr"])
                    self.assertEqual(by_year.loc[(1, 2022), "image_scene_date"], "2022-08-01")
                    self.assertEqual(by_year.loc[(1, 2023), "image_scene_date"], "2023-08-01")
                    self.assertTrue(pd.isna(by_year.loc[(1, 2024), "image_path"]))
                    self.assertTrue(pd.isna(by_year.loc[(2, 2023), "image_path"]))

                    river = pd.read_parquet(clean / "rivers.parquet").set_index("gfe_id")
                    self.assertEqual(river.loc[1, "image_count"], 2)
                    self.assertEqual(river.loc[1, "image_scene_date"], "2023-08-01")
                    self.assertTrue(river.loc[1, "has_image"])
                    self.assertFalse(river.loc[2, "has_image"])

                    site = json.loads((folder / "site.json").read_text())
                    self.assertEqual(site["other"], "keep")
                    self.assertIsNone(site["watershed_cde"])
                    self.assertEqual(site["image_metadata"]["2022"]["image_length_m"], 3000)
                    self.assertIsNone(site["image_metadata"]["2024"]["image_path"])
                    self.assertEqual(len(pd.read_parquet(clean / "river_image_metadata.parquet")), 3)
            finally:
                os.chdir(original)

    def test_duplicate_registry_keys_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            clean = Path(temp)
            pd.DataFrame({"gfe_id": [1]}).to_parquet(clean / "rivers.parquet")
            pd.DataFrame({"gfe_id": [1], "analysis_yr": [2022]}).to_parquet(clean / "images_metadata.parquet")
            pd.DataFrame({"gfe_id": [1, 1], "dataset_year": [2022, 2022]}).to_parquet(clean / "images_registry.parquet")
            with self.assertRaisesRegex(ValueError, "images_registry"):
                sync_image_metadata(clean)


if __name__ == "__main__":
    unittest.main()
