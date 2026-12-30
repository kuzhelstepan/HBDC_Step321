"""Synchronize per-site-year image metadata into clean tables and site JSON files."""

import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd


SITE_FIELDS = {
    "status": "image_status",
    "n_images": "image_count",
    "dataset_year": "image_dataset_year",
}
SCENE_FIELDS = {
    "image_path": "image_path",
    "file": "image_file",
    "scene_id": "image_scene_id",
    "scene_date": "image_scene_date",
    "cloud_pct": "image_cloud_pct",
    "date_window": "image_date_window",
    "collection": "image_collection",
    "bands": "image_bands",
    "size_px": "image_size_px",
    "tile_size_m": "image_width_m",
    "west": "image_bbox_west",
    "south": "image_bbox_south",
    "east": "image_bbox_east",
    "north": "image_bbox_north",
    "downloaded_at": "image_downloaded_at",
}
IMAGE_COLUMNS = [*SITE_FIELDS.values(), *SCENE_FIELDS.values(), "image_length_m"]


KEYS = ["gfe_id", "analysis_yr"]


def _check_keys(frame: pd.DataFrame, name: str, keys: list[str]) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{name} must have one non-null {'/'.join(keys)} per row")


def _write_site(path: Path, image_metadata: dict, gfe_id: int) -> None:
    site = json.loads(path.read_text())
    if int(site["gfe_id"]) != gfe_id:
        raise ValueError(f"Incorrect gfe_id in {path}")
    watershed = site.get("watershed_cde")
    if isinstance(watershed, float) and not math.isfinite(watershed):
        site["watershed_cde"] = None
    site["image_metadata"] = image_metadata
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(site, out, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _plain(values: dict) -> dict:
    return {key: None if pd.isna(value) else value.item() if hasattr(value, "item") else value
            for key, value in values.items()}


def sync_image_metadata(clean_dir: Path = Path("cleandata")) -> pd.DataFrame:
    """Write site-year image metadata, using the existing indices without downloading.

    The long and wide tables get the image columns of their own (gfe_id, analysis_yr). rivers.parquet gets
    the latest year's image (the latest year that has one, else the latest year) and the river's image count.
    Returns one row per site-year.
    """
    rivers = pd.read_parquet(clean_dir / "rivers.parquet")
    sites = pd.read_parquet(clean_dir / "images_metadata.parquet")
    registry = pd.read_parquet(clean_dir / "images_registry.parquet")
    if "dataset_year" in registry:
        registry = registry.rename(columns={"dataset_year": "analysis_yr"})
    _check_keys(rivers, "rivers", ["gfe_id"])
    _check_keys(sites, "images_metadata", KEYS)
    _check_keys(registry, "images_registry", KEYS)
    if not set(sites.gfe_id).issubset(set(rivers.gfe_id)):
        raise ValueError("images_metadata contains unknown river IDs")
    if not set(zip(registry.gfe_id, registry.analysis_yr)).issubset(set(zip(sites.gfe_id, sites.analysis_yr))):
        raise ValueError("images_registry contains unknown site-years")

    scene = registry[[*KEYS, *[f for f in SCENE_FIELDS if f != "dataset_year"]]].rename(columns=SCENE_FIELDS)
    scene["image_length_m"] = scene["image_width_m"]
    site_fields = sites[[*KEYS, *SITE_FIELDS]].rename(columns=SITE_FIELDS)
    result = site_fields.merge(scene, on=KEYS, how="left", validate="one_to_one")
    if not result.image_count.fillna(0).eq(result.image_path.notna().astype(int)).all():
        raise ValueError("Image counts do not match the one-image-per-site-year registry")
    for path in scene.image_path:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Registered image not found: {path}")
    folders = sites.drop_duplicates("gfe_id")[["gfe_id", "folder"]]
    for row in folders.itertuples(index=False):
        if not (Path(row.folder) / "site.json").is_file():
            raise FileNotFoundError(f"Missing site JSON for gfe_id {row.gfe_id}: {row.folder}")

    ranked = result.assign(_has=result.image_path.notna()).sort_values(["gfe_id", "_has", "analysis_yr"])
    latest = ranked.groupby("gfe_id").tail(1).drop(columns=["_has", "analysis_yr"])
    latest["image_count"] = latest.gfe_id.map(result.groupby("gfe_id").image_path.count())
    river_image = rivers[["gfe_id"]].merge(latest, on="gfe_id", how="left", validate="one_to_one")

    for table in ("rivers", "salmon_clean", "salmon_clean_wide"):
        path = clean_dir / f"{table}.parquet"
        frame = rivers if table == "rivers" else pd.read_parquet(path)
        frame = frame.drop(columns=IMAGE_COLUMNS, errors="ignore")
        if table == "rivers":
            frame = frame.merge(river_image, on="gfe_id", how="left", validate="one_to_one")
            frame["has_image"] = frame.image_path.notna()
        else:
            frame = frame.merge(result, on=KEYS, how="left", validate="many_to_one")
        frame.to_parquet(path, index=False)
        frame.to_csv(path.with_suffix(".csv"), index=False)

    result.to_parquet(clean_dir / "river_image_metadata.parquet", index=False)
    result.to_csv(clean_dir / "river_image_metadata.csv", index=False)

    for row in folders.itertuples(index=False):
        per_year = result[result.gfe_id == row.gfe_id].sort_values("analysis_yr")
        metadata = {str(int(y)): _plain(r) for y, r in zip(
            per_year.analysis_yr, per_year.drop(columns=KEYS).to_dict("records"))}
        _write_site(Path(row.folder) / "site.json", metadata, int(row.gfe_id))

    return result


if __name__ == "__main__":
    metadata = sync_image_metadata()
    print(f"Updated {len(metadata):,} site-years; {metadata.image_path.notna().sum():,} have images.")
