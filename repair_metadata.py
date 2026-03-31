"""Repair missing episode metadata entries in a LeRobot v3.0 dataset.

Scans data parquet files for episodes that exist in data but are missing
from the episodes metadata parquet, and reconstructs their metadata entries.

Usage:
    python repair_metadata.py <dataset_path>
    python repair_metadata.py ./data/anvil_openarm
"""

import sys
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    if len(sys.argv) < 2:
        print("Usage: python repair_metadata.py <dataset_path>")
        sys.exit(1)

    root = Path(sys.argv[1])
    ep_dir = root / "meta" / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"

    if not ep_dir.exists() or not data_dir.exists():
        print("Error: dataset structure not found")
        sys.exit(1)

    # 1. Collect all episodes from metadata
    meta_episodes = {}
    meta_schema = None
    for f in sorted(ep_dir.glob("*.parquet")):
        t = pq.read_table(str(f))
        if meta_schema is None and t.num_rows > 0:
            meta_schema = t.schema
        for i in range(t.num_rows):
            ep_idx = t.column("episode_index")[i].as_py()
            meta_episodes[ep_idx] = {col: t.column(col)[i].as_py() for col in t.column_names}

    print("Metadata has %d episodes: %s" % (len(meta_episodes), sorted(meta_episodes.keys())))

    # 2. Collect all episodes from data
    data_episodes = {}
    for f in sorted(data_dir.glob("*.parquet")):
        t = pq.read_table(str(f))
        for i in range(t.num_rows):
            ep_idx = t.column("episode_index")[i].as_py()
            if ep_idx not in data_episodes:
                data_episodes[ep_idx] = {"frames": 0, "file": f.name}
            data_episodes[ep_idx]["frames"] += 1

    print("Data has %d episodes: %s" % (len(data_episodes), sorted(data_episodes.keys())))

    # 3. Find orphaned episodes
    orphaned = sorted(set(data_episodes.keys()) - set(meta_episodes.keys()))
    if not orphaned:
        print("\nNo orphaned episodes found — nothing to repair.")
        return

    print("\nOrphaned episodes (data exists, metadata missing): %s" % orphaned)

    if meta_schema is None:
        print("Error: no valid metadata schema found to use as template")
        sys.exit(1)

    # 4. Build metadata entries for orphaned episodes using a template
    # Get a template row to know all required columns
    template_ep = list(meta_episodes.values())[0]
    template_cols = list(template_ep.keys())

    # Find the video keys from column names
    video_keys = set()
    for col in template_cols:
        if col.startswith("videos/") and "/from_timestamp" in col:
            vid_key = col.replace("/from_timestamp", "").replace("videos/", "")
            video_keys.add(vid_key)

    print("Video keys: %s" % sorted(video_keys))

    # We need to compute from_timestamp/to_timestamp for videos
    # For orphaned episodes, we estimate from frame count and fps
    info_path = root / "meta" / "info.json"
    with open(info_path) as f:
        info = json.load(f)
    fps = info.get("fps", 30)

    # Compute cumulative timestamp offsets from existing + orphaned episodes
    # First, get the last known to_timestamp from existing metadata
    all_eps_sorted = sorted(meta_episodes.keys())
    if all_eps_sorted:
        last_meta_ep = meta_episodes[all_eps_sorted[-1]]
        # Get any video key's to_timestamp as reference
        sample_vid_key = sorted(video_keys)[0] if video_keys else None
        if sample_vid_key:
            last_to_ts = last_meta_ep.get("videos/%s/to_timestamp" % sample_vid_key, 0)
        else:
            last_to_ts = 0
    else:
        last_to_ts = 0

    # Compute dataset_from_index for orphans
    # Find the max dataset_to_index from existing metadata
    max_to_index = 0
    for ep_data in meta_episodes.values():
        dto = ep_data.get("dataset_to_index", 0)
        if dto > max_to_index:
            max_to_index = dto

    new_rows = []
    current_from_index = max_to_index
    current_ts = last_to_ts

    for ep_idx in orphaned:
        num_frames = data_episodes[ep_idx]["frames"]
        duration = num_frames / fps

        row = {}
        row["episode_index"] = ep_idx
        row["tasks"] = template_ep.get("tasks", ["untitled"])
        row["length"] = num_frames

        # Data chunk/file indices — find which file this episode is in
        # Parse from data file
        for f in sorted(data_dir.glob("*.parquet")):
            t = pq.read_table(str(f), columns=["episode_index"])
            if ep_idx in set(t.column("episode_index").to_pylist()):
                chunk_idx = int(f.parent.name.replace("chunk-", ""))
                file_idx = int(f.stem.replace("file-", ""))
                row["data/chunk_index"] = chunk_idx
                row["data/file_index"] = file_idx
                break

        row["dataset_from_index"] = current_from_index
        row["dataset_to_index"] = current_from_index + num_frames
        current_from_index += num_frames

        # Video metadata
        for vid_key in sorted(video_keys):
            row["videos/%s/chunk_index" % vid_key] = 0
            row["videos/%s/file_index" % vid_key] = 0
            row["videos/%s/from_timestamp" % vid_key] = current_ts
            row["videos/%s/to_timestamp" % vid_key] = current_ts + duration

        current_ts += duration

        # Stats — use zeros/placeholders (not critical for loading)
        for col in template_cols:
            if col.startswith("stats/") and col not in row:
                row[col] = template_ep[col]
            if col.startswith("meta/episodes/"):
                if "chunk_index" in col:
                    row[col] = 0
                elif "file_index" in col:
                    # Put in same metadata file as existing orphans
                    row[col] = 0

        # Fill any remaining missing columns from template
        for col in template_cols:
            if col not in row:
                row[col] = template_ep[col]

        new_rows.append(row)
        print("  Reconstructed ep %d: %d frames, %.1fs" % (ep_idx, num_frames, duration))

    # 5. Add orphaned episodes to file-000.parquet (merge with existing)
    existing_table = pq.read_table(str(ep_dir / "file-000.parquet"))

    # Build new rows as a dict of lists
    new_dict = {col: [] for col in template_cols}
    for row in new_rows:
        for col in template_cols:
            new_dict[col].append(row[col])

    new_table = pa.Table.from_pydict(new_dict, schema=meta_schema)
    merged = pa.concat_tables([existing_table, new_table])

    # Sort by episode_index
    indices = merged.column("episode_index").to_pylist()
    sort_order = sorted(range(len(indices)), key=lambda i: indices[i])
    merged = merged.take(sort_order)

    # Write back
    out_path = ep_dir / "file-000.parquet"
    pq.write_table(merged, str(out_path), compression="snappy", use_dictionary=True)
    print("\nWrote %d episodes to %s" % (merged.num_rows, out_path))

    # 6. Update info.json
    info["total_episodes"] = merged.num_rows
    total_frames = sum(merged.column("length").to_pylist())
    info["total_frames"] = total_frames
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print("Updated info.json: %d episodes, %d frames" % (merged.num_rows, total_frames))

    # 7. Remove any other metadata files (everything is in file-000 now)
    for f in ep_dir.glob("*.parquet"):
        if f.name != "file-000.parquet":
            f.unlink()
            print("Removed extra metadata file: %s" % f.name)

    print("\nRepair complete!")


if __name__ == "__main__":
    main()
