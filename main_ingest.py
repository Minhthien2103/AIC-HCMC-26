import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import polars as pl

from src import config
from src.offline_pipeline.metadata_loader import MetadataLoader
from src.offline_pipeline.build_index import FAISSIndexBuilder
from src.offline_pipeline.objects_loader import ObjectStoreBuilder


def rekey_ocr(metadata_df: pl.DataFrame) -> None:
    """Point each OCR row at the nearest-in-time frame of this index, whose frames may be re-sampled."""
    source, target = config.OCR_SOURCE_PATH, config.OCR_PARQUET_PATH
    if source == target or not source.exists():
        return
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return  # already re-keyed, or freshly compiled by the OCR script for this index
    ocr = pl.read_parquet(source).sort("pts_time")
    frames = metadata_df.select(
        "video_id", "keyframe_name", "frame_id", pl.col("pts_time").alias("frame_time")
    ).sort("frame_time")
    rekeyed = (
        ocr.drop("keyframe_name", "frame_id")
        .join_asof(frames, left_on="pts_time", right_on="frame_time", by="video_id", strategy="nearest")
        .drop_nulls("keyframe_name")
        .group_by("video_id", "keyframe_name", maintain_order=True)
        .agg(pl.col("frame_id").first(), pl.col("frame_time").first().alias("pts_time"),
             pl.col("ocr_text").str.join(" "), pl.col("conf").max())
        .sort("video_id", "pts_time")
        .select(ocr.columns)
    )
    rekeyed.write_parquet(target)
    print(f"OCR rows re-keyed: {ocr.height} -> {rekeyed.height} ({target})")


def main():
    meta_loader = MetadataLoader(config_module = config)
    if not meta_loader.parse_csvs():
        raise RuntimeError("Metadata ingestion failed")
    meta_loader.save()

    idx_builder = FAISSIndexBuilder(config_module = config)
    if not idx_builder.build_index():
        raise RuntimeError("FAISS ingestion failed")
    idx_builder.save()
    rekey_ocr(meta_loader.master_df)

    obj_builder = ObjectStoreBuilder(config_module = config)
    # Object detections are optional and currently absent (OBJECT_CONF_THRESH is disabled in config).
    if config.OBJECTS_DIR.is_dir() and hasattr(config, "OBJECT_CONF_THRESH") and obj_builder.parse_jsons():
        obj_builder.save()
    else:
        print("Warning: object store was not rebuilt; continuing with retrieval-only indexes.")

    print("=== Ingestion Complete ===")
    print(f"Metadata rows: {meta_loader.master_df.height}")
    print(f"FAISS vectors: {idx_builder.index.ntotal}")
    print(f"Object rows: {obj_builder.objects_df.height if obj_builder.objects_df is not None else 0}")


if __name__ == "__main__":
    main()
