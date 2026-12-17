"""Prepares a 4-class 16 kHz mono WAV dataset from local ESC-50 / UrbanSound8K folders
and/or automatically streams missing clips via HuggingFace Datasets Server.

Class mapping (per project spec):
  0 - ambient_forest : chirping_birds, crow, wind, rain, insects, frog (+ crickets, water_drops)
  1 - chainsaw       : chainsaw, hand_saw
  2 - gunshot        : gun_shot
  3 - noise_other    : engine, engine_idling, drilling, jackhammer, thunderstorm, fireworks,
                       clapping (+ car_horn, siren, helicopter, dog_bark)

Strictly splits by source dataset fold to guarantee zero clip-level data leakage.
"""

import argparse
import csv
import io
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from dsp_reference import (
    CLASSES,
    DATA_CURATED_DIR,
    DATA_SPLITS_DIR,
    PROJECT_ROOT,
    SAMPLE_RATE,
)

HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"

ESC50_MAP: Dict[str, str] = {
    "chirping_birds": "ambient_forest",
    "crow": "ambient_forest",
    "wind": "ambient_forest",
    "rain": "ambient_forest",
    "insects": "ambient_forest",
    "frog": "ambient_forest",
    "crickets": "ambient_forest",
    "water_drops": "ambient_forest",
    "chainsaw": "chainsaw",
    "hand_saw": "chainsaw",
    "engine": "noise_other",
    "thunderstorm": "noise_other",
    "fireworks": "noise_other",
    "clapping": "noise_other",
    "car_horn": "noise_other",
    "siren": "noise_other",
    "helicopter": "noise_other",
}

US8K_MAP: Dict[str, str] = {
    "gun_shot": "gunshot",
    "engine_idling": "noise_other",
    "drilling": "noise_other",
    "jackhammer": "noise_other",
    "dog_bark": "noise_other",
}

# Target clip counts when downloading from HuggingFace (None = all available)
HF_DOWNLOAD_PLAN: List[Tuple[str, str, str, str, str, Optional[int]]] = [
    # Class 1: chainsaw (tree-cutting)
    ("chainsaw", "esc50", "ashraq/esc50", "category", "chainsaw", None),
    ("chainsaw", "esc50", "ashraq/esc50", "category", "hand_saw", None),
    # Class 2: gunshot (poaching / high-energy impulse)
    ("gunshot", "urbansound8k", "danavery/urbansound8K", "class", "gun_shot", None),
    # Class 0: ambient_forest
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "chirping_birds", 30),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "crow", 30),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "wind", 30),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "rain", 30),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "insects", 25),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "frog", 25),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "crickets", 25),
    ("ambient_forest", "esc50", "ashraq/esc50", "category", "water_drops", 20),
    # Class 3: noise_other (hard negatives)
    ("noise_other", "esc50", "ashraq/esc50", "category", "engine", 40),
    ("noise_other", "esc50", "ashraq/esc50", "category", "thunderstorm", 40),
    ("noise_other", "esc50", "ashraq/esc50", "category", "fireworks", 40),
    ("noise_other", "esc50", "ashraq/esc50", "category", "clapping", 40),
    ("noise_other", "esc50", "ashraq/esc50", "category", "car_horn", 20),
    ("noise_other", "esc50", "ashraq/esc50", "category", "siren", 20),
    ("noise_other", "esc50", "ashraq/esc50", "category", "helicopter", 20),
    ("noise_other", "urbansound8k", "danavery/urbansound8K", "class", "engine_idling", 40),
    ("noise_other", "urbansound8k", "danavery/urbansound8K", "class", "drilling", 40),
    ("noise_other", "urbansound8k", "danavery/urbansound8K", "class", "jackhammer", 40),
    ("noise_other", "urbansound8k", "danavery/urbansound8K", "class", "dog_bark", 30),
]


def assign_split(source_dataset: str, fold: int) -> str:
    if source_dataset == "esc50":
        if fold in (1, 2, 3):
            return "train"
        if fold == 4:
            return "val"
        return "test"
    if source_dataset == "urbansound8k":
        if fold <= 6:
            return "train"
        if fold in (7, 8):
            return "val"
        return "test"
    raise ValueError(f"Unknown source dataset: {source_dataset}")


def convert_to_16k_mono_pcm16(audio: np.ndarray, sr: int, out_path: Path) -> float:
    if audio.ndim == 2:
        mono = np.mean(audio, axis=1)
    else:
        mono = audio.astype(np.float32)

    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

    mono = np.clip(mono, -1.0, 1.0)
    pcm16 = (mono * 32767.0).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), pcm16, SAMPLE_RATE, subtype="PCM_16")
    return len(pcm16) / float(SAMPLE_RATE)


def fetch_filter_rows(
    session: requests.Session,
    dataset: str,
    where_clause: str,
    max_rows: Optional[int] = None,
) -> List[dict]:
    rows: List[dict] = []
    offset = 0
    page_size = 100
    while True:
        params = {
            "dataset": dataset,
            "config": "default",
            "split": "train",
            "where": where_clause,
            "offset": offset,
            "length": page_size,
        }
        resp = None
        for attempt in range(5):
            try:
                resp = session.get(HF_FILTER_URL, params=params, timeout=45)
                if resp.status_code == 200:
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

        if resp is None or resp.status_code != 200:
            raise RuntimeError(f"HF filter query failed for {dataset} ({where_clause})")

        data = resp.json()
        batch = data.get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        if max_rows is not None and len(rows) >= max_rows:
            return rows[:max_rows]
        total = data.get("num_rows_total", 0)
        offset += len(batch)
        if offset >= total:
            break
    return rows


def sample_balanced_by_fold(rows: List[dict], target_total: Optional[int]) -> List[dict]:
    if target_total is None or len(rows) <= target_total:
        return rows
    by_fold: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        by_fold[int(r["fold"])].append(r)
    selected: List[dict] = []
    folds = sorted(by_fold.keys())
    idx_per_fold = {f: 0 for f in folds}
    while len(selected) < target_total:
        progressed = False
        for f in folds:
            i = idx_per_fold[f]
            if i < len(by_fold[f]):
                selected.append(by_fold[f][i])
                idx_per_fold[f] += 1
                progressed = True
                if len(selected) >= target_total:
                    break
        if not progressed:
            break
    return selected


def ingest_local_esc50(esc50_dir: Path) -> List[dict]:
    meta_csv = esc50_dir / "meta" / "esc50.csv"
    audio_dir = esc50_dir / "audio"
    if not meta_csv.exists():
        raise FileNotFoundError(f"ESC-50 metadata not found at {meta_csv}")

    entries: List[dict] = []
    with open(meta_csv, "r", newline="") as f:
        for row in csv.DictReader(f):
            cat = row["category"]
            if cat not in ESC50_MAP:
                continue
            target_cls = ESC50_MAP[cat]
            fold = int(row["fold"])
            src_wav = audio_dir / row["filename"]
            if not src_wav.exists():
                continue
            out_path = DATA_CURATED_DIR / target_cls / f"esc50__{cat}__f{fold}__{src_wav.stem}.wav"
            if not out_path.exists():
                audio, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
                dur = convert_to_16k_mono_pcm16(audio, sr, out_path)
            else:
                dur = float(sf.info(str(out_path)).duration)
            entries.append(
                {
                    "filepath": str(out_path.relative_to(PROJECT_ROOT)),
                    "target_class": target_cls,
                    "source_dataset": "esc50",
                    "source_category": cat,
                    "fold": fold,
                    "group_id": str(row.get("src_file", src_wav.stem)),
                    "split": assign_split("esc50", fold),
                    "duration_sec": f"{dur:.3f}",
                }
            )
    return entries


def ingest_local_us8k(us8k_dir: Path) -> List[dict]:
    meta_csv = us8k_dir / "metadata" / "UrbanSound8K.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"UrbanSound8K metadata not found at {meta_csv}")

    entries: List[dict] = []
    with open(meta_csv, "r", newline="") as f:
        for row in csv.DictReader(f):
            cat = row["class"]
            if cat not in US8K_MAP:
                continue
            target_cls = US8K_MAP[cat]
            fold = int(row["fold"])
            src_wav = us8k_dir / "audio" / f"fold{fold}" / row["slice_file_name"]
            if not src_wav.exists():
                continue
            out_path = DATA_CURATED_DIR / target_cls / f"urbansound8k__{cat}__f{fold}__{src_wav.stem}.wav"
            if not out_path.exists():
                audio, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
                dur = convert_to_16k_mono_pcm16(audio, sr, out_path)
            else:
                dur = float(sf.info(str(out_path)).duration)
            entries.append(
                {
                    "filepath": str(out_path.relative_to(PROJECT_ROOT)),
                    "target_class": target_cls,
                    "source_dataset": "urbansound8k",
                    "source_category": cat,
                    "fold": fold,
                    "group_id": str(row.get("fsID", src_wav.stem)),
                    "split": assign_split("urbansound8k", fold),
                    "duration_sec": f"{dur:.3f}",
                }
            )
    return entries


def reuse_existing_raw_cache() -> Dict[str, Path]:
    """Indexes any previously downloaded 16 kHz WAVs in data/raw/ so they are reused instantly."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    index: Dict[str, Path] = {}
    if raw_dir.exists():
        for wav in raw_dir.rglob("*.wav"):
            if wav.stat().st_size > 44:
                index[wav.name] = wav
    return index


def download_from_huggingface() -> List[dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": "esp32-acoustic-guardian/2.0"})
    cached = reuse_existing_raw_cache()
    entries: List[dict] = []

    for target_cls, ds_tag, hf_ds, cat_col, cat_val, max_clips in HF_DOWNLOAD_PLAN:
        # Check if we already have curated/cached files matching this exact category
        prefix = f"{ds_tag}__{cat_val}__"
        existing_curated = sorted((DATA_CURATED_DIR / target_cls).glob(f"{prefix}*.wav"))
        existing_cached = sorted(p for name, p in cached.items() if name.startswith(prefix))

        # Copy cached files into curated/<target_cls> if needed (handles hand_saw -> chainsaw remap!)
        if existing_cached and len(existing_curated) < len(existing_cached):
            (DATA_CURATED_DIR / target_cls).mkdir(parents=True, exist_ok=True)
            for src_p in existing_cached:
                dst_p = DATA_CURATED_DIR / target_cls / src_p.name
                if not dst_p.exists():
                    shutil.copy2(src_p, dst_p)
            existing_curated = sorted((DATA_CURATED_DIR / target_cls).glob(f"{prefix}*.wav"))

        if existing_curated and (max_clips is None or len(existing_curated) >= min(max_clips, 20)):
            # Reuse locally cached clips directly without hitting network!
            print(f"Reusing {len(existing_curated):3d} local clips: {target_cls:14s} <- {ds_tag}:{cat_val}")
            for p in existing_curated:
                # Filename format: <ds_tag>__<cat_val>__f<fold>__<stem>.wav
                parts = p.stem.split("__")
                fold = int(parts[2][1:]) if len(parts) >= 3 and parts[2].startswith("f") else 1
                dur = float(sf.info(str(p)).duration)
                entries.append(
                    {
                        "filepath": str(p.relative_to(PROJECT_ROOT)),
                        "target_class": target_cls,
                        "source_dataset": ds_tag,
                        "source_category": cat_val,
                        "fold": fold,
                        "group_id": parts[3] if len(parts) >= 4 else p.stem,
                        "split": assign_split(ds_tag, fold),
                        "duration_sec": f"{dur:.3f}",
                    }
                )
            continue

        where = f'"{cat_col}"=\'{cat_val}\''
        print(f"Downloading from HF: {target_cls:14s} <- {ds_tag}:{cat_val} ...", flush=True)
        fetch_cap = (max_clips * 3) if max_clips is not None else None
        rows = fetch_filter_rows(session, hf_ds, where, max_rows=fetch_cap)
        rows = sample_balanced_by_fold(rows, max_clips)
        print(f"  Selected {len(rows)} clips", flush=True)

        for row in rows:
            fold = int(row["fold"])
            if ds_tag == "esc50":
                group_id = str(row.get("src_file", row["filename"]))
                stem = Path(row["filename"]).stem
            else:
                group_id = str(row.get("fsID", row["slice_file_name"]))
                stem = Path(row["slice_file_name"]).stem

            out_name = f"{ds_tag}__{cat_val}__f{fold}__{stem}.wav"
            out_path = DATA_CURATED_DIR / target_cls / out_name

            if out_path.exists() and out_path.stat().st_size > 44:
                dur = float(sf.info(str(out_path)).duration)
            elif out_name in cached:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached[out_name], out_path)
                dur = float(sf.info(str(out_path)).duration)
            else:
                audio_url = row["audio"][0]["src"]
                resp = None
                for attempt in range(4):
                    try:
                        resp = session.get(audio_url, timeout=45)
                        if resp.status_code == 200:
                            break
                        if resp.status_code in (429, 500, 502, 503, 504):
                            time.sleep(1.5 ** attempt)
                            continue
                        resp.raise_for_status()
                    except requests.RequestException:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 ** attempt)
                audio, sr = sf.read(io.BytesIO(resp.content), dtype="float32", always_2d=True)
                dur = convert_to_16k_mono_pcm16(audio, sr, out_path)

            entries.append(
                {
                    "filepath": str(out_path.relative_to(PROJECT_ROOT)),
                    "target_class": target_cls,
                    "source_dataset": ds_tag,
                    "source_category": cat_val,
                    "fold": fold,
                    "group_id": group_id,
                    "split": assign_split(ds_tag, fold),
                    "duration_sec": f"{dur:.3f}",
                }
            )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 4-class 16 kHz audio dataset.")
    parser.add_argument("--esc50-dir", type=Path, default=None, help="Path to local ESC-50 root directory")
    parser.add_argument("--us8k-dir", type=Path, default=None, help="Path to local UrbanSound8K root directory")
    parser.add_argument("--download-hf", action="store_true", help="Stream/download missing clips from HuggingFace")
    args = parser.parse_args()

    DATA_CURATED_DIR.mkdir(parents=True, exist_ok=True)
    DATA_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[dict] = []
    if args.esc50_dir:
        manifest_rows.extend(ingest_local_esc50(args.esc50_dir))
    if args.us8k_dir:
        manifest_rows.extend(ingest_local_us8k(args.us8k_dir))
    if args.download_hf or (not args.esc50_dir and not args.us8k_dir):
        manifest_rows.extend(download_from_huggingface())

    manifest_path = DATA_SPLITS_DIR / "manifest.csv"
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
        writer.writerows(manifest_rows)

    counts = defaultdict(lambda: defaultdict(int))
    for r in manifest_rows:
        counts[r["target_class"]][r["split"]] += 1

    print("\nDataset preparation complete! Clip counts by class & split:")
    for cls in CLASSES:
        print(f"  {cls:15s}: train={counts[cls]['train']:4d}, val={counts[cls]['val']:3d}, test={counts[cls]['test']:3d}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
