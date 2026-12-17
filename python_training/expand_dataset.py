"""Expands the 4-class dataset with hundreds of diverse real YouTube (AudioSet) and
Freesound (FSD50K-16k) chainsaw, gunshot, forest ambient, and hard-negative clips
via columnar Parquet HTTP range reads (downloads only matching row groups).

Also remaps ESC-50 hand_saw -> noise_other so `chainsaw` stays 100% pure chainsaw.
"""

import csv
import hashlib
import io
import math
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fsspec
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi
from scipy.signal import resample_poly

from dsp_reference import (
    CLASSES,
    DATA_CURATED_DIR,
    DATA_SPLITS_DIR,
    PROJECT_ROOT,
    SAMPLE_RATE,
)

LOCK = threading.Lock()
QUOTA_COUNTS = defaultdict(int)


def convert_bytes_to_16k_wav(audio_bytes: bytes, out_path: Path) -> Optional[float]:
    try:
        audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
        if len(mono) < int(0.4 * sr):
            return None
        if sr != SAMPLE_RATE:
            g = math.gcd(int(sr), SAMPLE_RATE)
            mono = resample_poly(mono, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
        mono = np.clip(mono, -1.0, 1.0)
        pcm16 = (mono * 32767.0).astype(np.int16)
        if int(np.max(np.abs(pcm16))) < 128:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), pcm16, SAMPLE_RATE, subtype="PCM_16")
        return len(pcm16) / float(SAMPLE_RATE)
    except Exception:
        return None


def classify_fsd_labels(labels: List[str]) -> Optional[Tuple[str, str]]:
    lset = set(labels)
    has_chain = "Chainsaw" in lset
    has_gun = "Gunshot_and_gunfire" in lset
    has_music = "Music" in lset
    if has_chain and has_gun:
        return None
    if has_chain and not has_music:
        return ("chainsaw", "fsd_chainsaw")
    if has_gun and not has_music:
        return ("gunshot", "fsd_gunshot")
    if not has_chain and not has_gun:
        if lset & {"Fireworks", "Applause", "Thunder", "Drill", "Power_tool", "Sawing", "Speech", "Music", "Engine"}:
            with LOCK:
                if QUOTA_COUNTS["fsd_noise"] >= 160:
                    return None
                QUOTA_COUNTS["fsd_noise"] += 1
            return ("noise_other", "fsd_noise")
        if (lset & {"Bird", "Wind", "Rain", "Cricket", "Frog"}) and not (lset & {"Speech", "Music", "Vehicle", "Engine"}):
            with LOCK:
                if QUOTA_COUNTS["fsd_forest"] >= 100:
                    return None
                QUOTA_COUNTS["fsd_forest"] += 1
            return ("ambient_forest", "fsd_forest")
    return None


def classify_audioset_labels(labels: List[str]) -> Optional[Tuple[str, str]]:
    lset = set(labels)
    has_chain = "Chainsaw" in lset
    has_gun = any(x in lset for x in ("Gunshot, gunfire", "Machine gun", "Fusillade"))
    has_music = "Music" in lset
    if has_chain and has_gun:
        return None
    if has_chain and not has_music:
        return ("chainsaw", "audioset_chainsaw")
    if has_gun and not has_music:
        return ("gunshot", "audioset_gunshot")
    if not has_chain and not has_gun:
        if lset & {"Speech", "Music", "Applause", "Fireworks", "Explosion", "Thunder", "Power tool", "Drill", "Sawing", "Engine", "Vehicle"}:
            with LOCK:
                if QUOTA_COUNTS["as_noise"] >= 180:
                    return None
                QUOTA_COUNTS["as_noise"] += 1
            return ("noise_other", "audioset_noise")
        if (lset & {"Bird", "Bird vocalization, bird call, bird song", "Wind", "Rain", "Cricket", "Frog"}) and not (lset & {"Speech", "Music", "Vehicle", "Engine"}):
            with LOCK:
                if QUOTA_COUNTS["as_forest"] >= 100:
                    return None
                QUOTA_COUNTS["as_forest"] += 1
            return ("ambient_forest", "audioset_forest")
    return None


def process_fsd_shard(fn: str) -> List[dict]:
    fs = fsspec.filesystem("https", block_size=65536)
    url = f"https://huggingface.co/datasets/quinnlue/FSD50K-16k/resolve/main/{fn}"
    if fn.startswith("data/train"):
        split = "train"
    elif fn.startswith("data/validation"):
        split = "val"
    else:
        split = "test"

    entries: List[dict] = []
    try:
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                meta_tbl = pf.read_row_group(rg, columns=["freesound_id", "labels"])
                ids = meta_tbl["freesound_id"].to_pylist()
                labs_list = meta_tbl["labels"].to_pylist()

                matches = []
                for idx, (fid, labs) in enumerate(zip(ids, labs_list)):
                    res = classify_fsd_labels(labs or [])
                    if res is not None:
                        matches.append((idx, str(fid), res[0], res[1]))

                if not matches:
                    continue

                aud_tbl = pf.read_row_group(rg, columns=["audio"])
                aud_col = aud_tbl["audio"]
                for idx, fid, target_cls, src_cat in matches:
                    out_path = DATA_CURATED_DIR / target_cls / f"fsd50k__{src_cat}__{split}__{fid}.wav"
                    if out_path.exists() and out_path.stat().st_size > 44:
                        dur = float(sf.info(str(out_path)).duration)
                    else:
                        b = aud_col[idx].as_py()["bytes"]
                        dur = convert_bytes_to_16k_wav(b, out_path)
                        if dur is None:
                            continue
                    entries.append(
                        {
                            "filepath": str(out_path.relative_to(PROJECT_ROOT)),
                            "target_class": target_cls,
                            "source_dataset": "fsd50k",
                            "source_category": src_cat,
                            "fold": 0,
                            "group_id": f"fsd_{fid}",
                            "split": split,
                            "duration_sec": f"{dur:.3f}",
                        }
                    )
    except Exception as e:
        print(f"  [WARN] FSD50K shard {fn} error: {e}", flush=True)
    return entries


def process_audioset_shard(fn: str) -> List[dict]:
    fs = fsspec.filesystem("https", block_size=65536)
    url = f"https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/{fn}"
    is_eval = fn.startswith("data/eval/")

    entries: List[dict] = []
    try:
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                meta_tbl = pf.read_row_group(rg, columns=["video_id", "human_labels"])
                vids = meta_tbl["video_id"].to_pylist()
                labs_list = meta_tbl["human_labels"].to_pylist()

                matches = []
                for idx, (vid, labs) in enumerate(zip(vids, labs_list)):
                    res = classify_audioset_labels(labs or [])
                    if res is not None:
                        matches.append((idx, str(vid), res[0], res[1]))

                if not matches:
                    continue

                aud_tbl = pf.read_row_group(rg, columns=["audio"])
                aud_col = aud_tbl["audio"]
                for idx, vid, target_cls, src_cat in matches:
                    if is_eval:
                        split = "test"
                    else:
                        h = int(hashlib.md5(vid.encode()).hexdigest()[:8], 16) % 100
                        split = "val" if h < 15 else "train"
                    safe_vid = vid.replace("/", "_")
                    out_path = DATA_CURATED_DIR / target_cls / f"audioset__{src_cat}__{split}__{safe_vid}.wav"
                    if out_path.exists() and out_path.stat().st_size > 44:
                        dur = float(sf.info(str(out_path)).duration)
                    else:
                        b = aud_col[idx].as_py()["bytes"]
                        dur = convert_bytes_to_16k_wav(b, out_path)
                        if dur is None:
                            continue
                    entries.append(
                        {
                            "filepath": str(out_path.relative_to(PROJECT_ROOT)),
                            "target_class": target_cls,
                            "source_dataset": "audioset",
                            "source_category": src_cat,
                            "fold": 0,
                            "group_id": f"yt_{safe_vid}",
                            "split": split,
                            "duration_sec": f"{dur:.3f}",
                        }
                    )
    except Exception as e:
        print(f"  [WARN] AudioSet shard {fn} error: {e}", flush=True)
    return entries


def main() -> None:
    manifest_path = DATA_SPLITS_DIR / "manifest.csv"
    existing_rows: List[dict] = []
    seen_paths = set()

    if manifest_path.exists():
        with open(manifest_path, "r", newline="") as f:
            for r in csv.DictReader(f):
                # Remap ESC-50 hand_saw out of chainsaw -> noise_other so chainsaw is 100% pure chainsaw!
                if r["source_category"] == "hand_saw" and r["target_class"] == "chainsaw":
                    r["target_class"] = "noise_other"
                if r["filepath"] not in seen_paths:
                    existing_rows.append(r)
                    seen_paths.add(r["filepath"])

    api = HfApi()
    fsd_info = api.dataset_info("quinnlue/FSD50K-16k", files_metadata=True)
    fsd_shards = sorted(s.rfilename for s in fsd_info.siblings if s.rfilename.endswith(".parquet"))

    as_info = api.dataset_info("agkphysics/AudioSet", files_metadata=True)
    as_shards = sorted(
        s.rfilename
        for s in as_info.siblings
        if (s.rfilename.startswith("data/bal_train/") or s.rfilename.startswith("data/eval/"))
        and s.rfilename.endswith(".parquet")
    )

    print(f"Scanning {len(fsd_shards)} FSD50K-16k shards with 8 workers...", flush=True)
    new_entries: List[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_fsd_shard, fn): fn for fn in fsd_shards}
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            new_entries.extend(res)
            if done % 5 == 0 or done == len(fsd_shards):
                print(f"  FSD50K progress: {done}/{len(fsd_shards)} shards ({len(new_entries)} clips so far)", flush=True)

    fsd_count = len(new_entries)
    print(f"Scanning {len(as_shards)} AudioSet (YouTube) shards with 8 workers...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_audioset_shard, fn): fn for fn in as_shards}
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            new_entries.extend(res)
            if done % 10 == 0 or done == len(as_shards):
                print(
                    f"  AudioSet progress: {done}/{len(as_shards)} shards "
                    f"({len(new_entries) - fsd_count} AudioSet clips so far)",
                    flush=True,
                )

    for e in new_entries:
        if e["filepath"] not in seen_paths:
            existing_rows.append(e)
            seen_paths.add(e["filepath"])

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filepath",
                "target_class",
                "source_dataset",
                "source_category",
                "fold",
                "group_id",
                "split",
                "duration_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(existing_rows)

    counts = defaultdict(lambda: defaultdict(int))
    by_src = defaultdict(lambda: defaultdict(int))
    for r in existing_rows:
        counts[r["target_class"]][r["split"]] += 1
        by_src[r["target_class"]][r["source_dataset"]] += 1

    print("\nExpanded dataset summary (clips by class & split):")
    for cls in CLASSES:
        srcs = ", ".join(f"{k}={v}" for k, v in sorted(by_src[cls].items()))
        print(
            f"  {cls:15s}: train={counts[cls]['train']:4d}, val={counts[cls]['val']:3d}, "
            f"test={counts[cls]['test']:3d} | sources: {srcs}"
        )


if __name__ == "__main__":
    main()
