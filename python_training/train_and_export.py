"""Trains a compact int8-quantized MFCC 2D CNN for ESP32, evaluates both standard and
ESP32 250ms-trigger-aligned gunshot accuracy, and exports C++ headers:
  - firmware/edge_node/dsp_mfcc.h
  - firmware/edge_node/model_data.h
  - firmware/edge_node/test_vectors.h
"""

import csv
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.signal import butter, resample, sosfilt
from sklearn.metrics import classification_report, confusion_matrix

from dsp_reference import (
    ARTIFACTS_DIR,
    CLASS_TO_IDX,
    CLASSES,
    DATA_SPLITS_DIR,
    EDGE_FIRMWARE_DIR,
    NUM_CLASSES,
    NUM_FRAMES,
    NUM_MFCC,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    WINDOW_STRIDE_SAMPLES,
    extract_mfcc,
    generate_dsp_mfcc_header_code,
)

tf.keras.utils.set_random_seed(RANDOM_SEED)

IMPULSIVE_HARD_NEGATIVES = {"fireworks", "clapping", "thunderstorm"}


def load_wav_int16(path: Path) -> np.ndarray:
    data, _ = sf.read(str(path), dtype="int16")
    if data.ndim > 1:
        data = data[:, 0]
    return data


def generate_breadboard_noise(n: int, target_rms: float, rng: np.random.Generator) -> np.ndarray:
    """Generates white or 1/f pink noise scaled to `target_rms` (int16 units)
    to simulate the INMP441 breadboard acoustic/electrical noise floor."""
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    if rng.random() < 0.55:
        # 1/f pink noise via spectral shaping
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        scale = np.ones_like(freqs, dtype=np.float32)
        scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1.0))
        pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
        noise = pink
    else:
        noise = white
    cur_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-6)
    return noise * (target_rms / cur_rms)


def apply_random_highpass(
    x: np.ndarray,
    rng: np.random.Generator,
    low_hz: float = 200.0,
    high_hz: float = 600.0,
) -> np.ndarray:
    """Applies a 2nd-order Butterworth high-pass filter (200-600 Hz) to simulate
    bass-limited phone/laptop speakers during live demos."""
    cutoff_hz = float(rng.uniform(low_hz, high_hz))
    sos = butter(2, cutoff_hz / (SAMPLE_RATE * 0.5), btype="highpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def make_trigger_aligned_window(
    clip: np.ndarray,
    onset_sample: int,
    bg_pool: List[np.ndarray],
    rng: np.random.Generator,
    use_forest_bg: bool = True,
    apply_domain_aug: bool = False,
) -> np.ndarray:
    """Places a clip's impulse onset at `onset_sample` (e.g. 11,904 = 744ms -> 256ms tail)
    with realistic ambient or INMP441 white/pink breadboard lead-in noise before the impulse."""
    pk = int(np.argmax(np.abs(clip)))
    # Back up ~25 ms before peak to capture the full rising edge
    src_start = max(0, pk - 400)
    avail = len(clip) - src_start
    tail_len = min(WINDOW_SAMPLES - onset_sample, avail)

    if use_forest_bg and bg_pool and rng.random() < 0.45:
        bg = bg_pool[int(rng.integers(0, len(bg_pool)))].astype(np.float32)
        bg_rms = float(np.sqrt(np.mean(bg * bg)) + 1e-6)
        target_rms = float(rng.uniform(45.0, 220.0))
        win = bg * (target_rms / bg_rms)
    else:
        room_rms = float(rng.uniform(35.0, 160.0))
        win = generate_breadboard_noise(WINDOW_SAMPLES, room_rms, rng)

    seg = clip[src_start : src_start + tail_len].astype(np.float32)
    if apply_domain_aug and rng.random() < 0.65:
        seg = apply_random_highpass(seg, rng, 200.0, 600.0)
        if rng.random() < 0.50:
            pk_s = float(np.max(np.abs(seg)) + 1e-6)
            seg = (np.tanh(1.8 * (seg / pk_s)) / np.tanh(1.8)) * pk_s

    # Scale impulse across soft distant phone playback (900) up to loud close audio (28,000)
    seg_peak = float(np.max(np.abs(seg)) + 1e-6)
    target_peak = float(rng.uniform(900.0, 28000.0))
    seg = seg * (target_peak / seg_peak)

    win[onset_sample : onset_sample + tail_len] += seg
    if apply_domain_aug and rng.random() < 0.70:
        win += generate_breadboard_noise(WINDOW_SAMPLES, float(rng.uniform(30.0, 140.0)), rng)
    return np.clip(np.round(win), -32768, 32767).astype(np.int16)


def slice_clip_windows(
    samples: np.ndarray,
    target_class: str,
    is_train: bool,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    n = len(samples)
    if n == 0:
        return []

    if n < WINDOW_SAMPLES:
        pad_total = WINDOW_SAMPLES - n
        left = int(rng.integers(0, pad_total + 1)) if is_train else 0
        win = np.pad(samples, (left, pad_total - left), mode="constant", constant_values=0)
        return [win] if int(np.max(np.abs(win))) >= 64 else []

    if target_class == "gunshot":
        stride = WINDOW_SAMPLES // 4  # 0.25s
        candidates: List[Tuple[int, np.ndarray]] = []
        for start in range(0, n - WINDOW_SAMPLES + 1, stride):
            w = samples[start : start + WINDOW_SAMPLES]
            candidates.append((int(np.max(np.abs(w))), w))
        if not candidates:
            return []
        clip_peak = max(p for p, _ in candidates)
        if clip_peak < 64:
            return []
        thresh = max(64, int(0.35 * clip_peak))
        selected = [w for p, w in candidates if p >= thresh]
        return selected if selected else [max(candidates, key=lambda x: x[0])[1]]

    stride = 8000 if n > 80000 else (4000 if (is_train and target_class == "chainsaw") else WINDOW_STRIDE_SAMPLES)
    clip_rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)) + 1e-6)
    windows: List[np.ndarray] = []
    for start in range(0, n - WINDOW_SAMPLES + 1, stride):
        w = samples[start : start + WINDOW_SAMPLES]
        if int(np.max(np.abs(w))) < 64:
            continue
        # For long multi-second chainsaw clips (e.g. 10s AudioSet YouTube clips),
        # keep only active loud buzzing segments (skips YouTube intro talking/pauses)
        if target_class == "chainsaw" and n >= 48000:
            w_rms = float(np.sqrt(np.mean(w.astype(np.float32) ** 2)))
            if w_rms < 0.50 * clip_rms:
                continue
        windows.append(w)
    if not windows and n >= WINDOW_SAMPLES and int(np.max(np.abs(samples))) >= 64:
        windows.append(samples[:WINDOW_SAMPLES])
    return windows


def apply_speaker_sim(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulates bass-limited phone/laptop speakers (200-600 Hz HPF + soft compression)."""
    filtered = apply_random_highpass(x, rng, 200.0, 600.0)
    peak = float(np.max(np.abs(filtered)) + 1e-6)
    norm = filtered / peak
    compressed = np.tanh(1.8 * norm) / np.tanh(1.8)
    return compressed * peak


def augment_waveform(
    samples: np.ndarray,
    target_class: str,
    forest_pool: List[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    x = samples.astype(np.float32)

    # 1. Speed / RPM perturbation (+/- 10%) for continuous / motor / nature sounds
    if target_class in ("chainsaw", "noise_other", "ambient_forest") and rng.random() < 0.45:
        rate = float(rng.uniform(0.90, 1.10))
        new_len = int(round(WINDOW_SAMPLES / rate))
        resampled = resample(x, new_len).astype(np.float32)
        if len(resampled) >= WINDOW_SAMPLES:
            x = resampled[:WINDOW_SAMPLES]
        else:
            x = np.pad(resampled, (0, WINDOW_SAMPLES - len(resampled)), mode="wrap")

    # 2. Time shift
    shift = int(rng.integers(-3200, 3201))
    if shift != 0:
        if target_class == "gunshot":
            shifted = np.zeros_like(x)
            if shift > 0:
                shifted[shift:] = x[:-shift]
            else:
                shifted[:shift] = x[-shift:]
            x = shifted
        else:
            x = np.roll(x, shift)

    # 3. Acoustic domain augmentation: random 200-600 Hz high-pass filter (bass-limited speakers)
    if rng.random() < 0.60:
        if rng.random() < 0.45:
            x = apply_speaker_sim(x, rng)
        else:
            x = apply_random_highpass(x, rng, 200.0, 600.0)

    # 4. Random gain scaling (covers distant quiet events up to loud close events)
    gain = float(rng.uniform(0.12, 1.0))
    x = x * gain

    # 5. Mix background forest noise at 6..22 dB SNR
    if target_class != "ambient_forest" and forest_pool and rng.random() < 0.50:
        bg = forest_pool[int(rng.integers(0, len(forest_pool)))].astype(np.float32)
        sig_rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        bg_rms = float(np.sqrt(np.mean(bg * bg)) + 1e-6)
        snr_db = float(rng.uniform(6.0, 22.0))
        desired_bg_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x = x + bg * (desired_bg_rms / bg_rms)

    # 6. INMP441 breadboard white/pink noise floor (~30..150 RMS)
    if rng.random() < 0.70:
        noise_rms = float(rng.uniform(30.0, 150.0))
        x = x + generate_breadboard_noise(WINDOW_SAMPLES, noise_rms, rng)

    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def extract_recorded_windows(
    samples: np.ndarray,
    target_class: str,
    rng: np.random.Generator,
    is_train: bool,
) -> List[np.ndarray]:
    """Slices real ESP32 INMP441 recorded audio (data/recorded/<class>/*.wav).
    For gunshot recordings, detects individual impulse peaks and aligns them to
    ESP32 Path-A's 16-frame (~256 ms) post-trigger ringBuffer position (t ~ 744 ms)."""
    n = len(samples)
    if n < WINDOW_SAMPLES:
        return []

    if target_class == "gunshot":
        abs_sig = np.abs(samples.astype(np.int32))
        global_peak = int(np.max(abs_sig))
        if global_peak < 600:
            return []
        thresh = max(800, int(0.25 * global_peak))
        min_gap = 8000  # 0.5 s between distinct shots
        peaks: List[int] = []
        i = 0
        while i < n:
            if abs_sig[i] >= thresh:
                # Find local maximum inside next 150 ms
                end_win = min(n, i + 2400)
                pk = i + int(np.argmax(abs_sig[i:end_win]))
                peaks.append(pk)
                i = pk + min_gap
            else:
                i += 64

        windows: List[np.ndarray] = []
        for pk in peaks:
            # Train across BOTH exact Path-A 256ms tail (11904) AND full sliding-window positions (1000..13600)
            offsets = [11904]
            if is_train:
                offsets.extend([int(rng.integers(1000, 13600)) for _ in range(5)])
            else:
                offsets.append(6000)
            for onset in offsets:
                start = pk - onset
                end = start + WINDOW_SAMPLES
                if start >= 0 and end <= n:
                    windows.append(samples[start:end].copy())
                elif end <= n:
                    pad_l = -start
                    windows.append(np.pad(samples[0:end], (pad_l, 0), mode="edge"))
                elif start >= 0:
                    pad_r = end - n
                    windows.append(np.pad(samples[start:n], (0, pad_r), mode="edge"))
        return windows

    stride = 4000 if (is_train and target_class == "chainsaw") else WINDOW_STRIDE_SAMPLES
    starts = list(range(0, n - WINDOW_SAMPLES + 1, stride))
    all_rms = [float(np.sqrt(np.mean(samples[s:s + WINDOW_SAMPLES].astype(np.float32) ** 2))) for s in starts]
    # Relative to the recording's own LOUD level (90th percentile window RMS): windows far below it
    # are silent gaps between YouTube clips / spoken sentences, not chainsaw/noise_other. A recording
    # that is loud from start to end keeps every window.
    loud_rms = float(np.percentile(all_rms, 90)) if all_rms else 0.0
    windows = []
    for start, rms in zip(starts, all_rms):
        w = samples[start : start + WINDOW_SAMPLES]
        if target_class == "chainsaw" and rms < max(160.0, 0.35 * loud_rms):
            continue
        if target_class == "noise_other" and rms < max(60.0, 0.20 * loud_rms):
            continue
        if int(np.max(np.abs(w))) >= 64:
            windows.append(w)
    return windows


def load_recorded_esp32_data(rng: np.random.Generator) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
    """Loads optional user-recorded ESP32 INMP441 WAVs from data/recorded/<class>/,
    chronologically splitting each recording 80% train / 20% val with a 1-second gap."""
    rec_dir = PROJECT_ROOT / "data" / "recorded"
    rec_train: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSES}
    rec_val: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSES}
    if not rec_dir.exists():
        return rec_train, rec_val

    found_any = False
    for cls in CLASSES:
        cls_dir = rec_dir / cls
        if not cls_dir.exists():
            continue
        for wav_path in sorted(cls_dir.glob("*.wav")):
            samples = load_wav_int16(wav_path)
            if len(samples) < WINDOW_SAMPLES * 2:
                continue
            found_any = True
            split_idx = int(len(samples) * 0.80)
            train_part = samples[: max(0, split_idx - WINDOW_SAMPLES // 2)]
            val_part = samples[min(len(samples), split_idx + WINDOW_SAMPLES // 2) :]
            rec_train[cls].extend(extract_recorded_windows(train_part, cls, rng, is_train=True))
            rec_val[cls].extend(extract_recorded_windows(val_part, cls, rng, is_train=False))

    if found_any:
        print("Detected real ESP32 INMP441 calibration recordings (data/recorded/):")
        print("  rec_train:", ", ".join(f"{c}={len(rec_train[c])}" for c in CLASSES))
        print("  rec_val  :", ", ".join(f"{c}={len(rec_val[c])}" for c in CLASSES))
    return rec_train, rec_val


def load_manifest() -> List[dict]:
    manifest_path = DATA_SPLITS_DIR / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run prepare_data.py first.")
    with open(manifest_path, "r", newline="") as f:
        return list(csv.DictReader(f))


def build_datasets(target_train_per_class: int = 2000):
    rng = np.random.default_rng(RANDOM_SEED)
    manifest = load_manifest()

    raw_by_split: Dict[str, Dict[str, List[np.ndarray]]] = {
        "train": {c: [] for c in CLASSES},
        "val": {c: [] for c in CLASSES},
        "test": {c: [] for c in CLASSES},
    }
    train_gunshot_clips: List[np.ndarray] = []
    train_impulsive_neg_clips: List[np.ndarray] = []
    val_gunshot_clips: List[np.ndarray] = []
    val_impulsive_neg_clips: List[np.ndarray] = []
    test_gunshot_clips: List[np.ndarray] = []
    test_impulsive_neg_clips: List[np.ndarray] = []

    for row in manifest:
        split = row["split"]
        cls = row["target_class"]
        cat = row["source_category"]
        wav_path = PROJECT_ROOT / row["filepath"]
        samples = load_wav_int16(wav_path)

        wins = slice_clip_windows(samples, cls, is_train=(split == "train"), rng=rng)
        raw_by_split[split][cls].extend(wins)

        if cls == "gunshot" and int(np.max(np.abs(samples))) >= 64:
            if split == "train":
                train_gunshot_clips.append(samples)
            elif split == "val":
                val_gunshot_clips.append(samples)
            else:
                test_gunshot_clips.append(samples)
        elif cat in IMPULSIVE_HARD_NEGATIVES and int(np.max(np.abs(samples))) >= 64:
            if split == "train":
                train_impulsive_neg_clips.append(samples)
            elif split == "val":
                val_impulsive_neg_clips.append(samples)
            else:
                test_impulsive_neg_clips.append(samples)

    print("Base unaugmented 1-second windows per class:")
    for split in ("train", "val", "test"):
        summary = ", ".join(f"{c}={len(raw_by_split[split][c])}" for c in CLASSES)
        print(f"  {split:5s}: {summary}")

    forest_train_pool = raw_by_split["train"]["ambient_forest"]
    forest_val_pool = raw_by_split["val"]["ambient_forest"]
    rec_train, rec_val = load_recorded_esp32_data(rng)

    # Mix real recorded INMP441 room background into forest_train_pool so ALL public clips
    # inherit the user's real microphone + room acoustics!
    if rec_train["ambient_forest"]:
        bg_mix_pool = forest_train_pool + rec_train["ambient_forest"] * 8
    else:
        bg_mix_pool = forest_train_pool

    train_features: List[np.ndarray] = []
    train_labels: List[int] = []

    for cls in CLASSES:
        pool = raw_by_split["train"][cls]
        rec_pool = rec_train[cls]
        label = CLASS_TO_IDX[cls]

        # 0. Real ESP32 INMP441 recordings (oversampled up to ~25% of the per-class quota so the
        #    model adapts strongly to the user's mic/room without overfitting to one video)
        rec_added = 0
        if rec_pool:
            target_rec = min(1500, max(len(rec_pool), int(target_train_per_class * 0.25)))
            for w in rec_pool:
                train_features.append(extract_mfcc(w))
                train_labels.append(label)
            for _ in range(max(0, target_rec - len(rec_pool))):
                base_w = rec_pool[int(rng.integers(0, len(rec_pool)))]
                x = base_w.astype(np.float32) * float(rng.uniform(0.25, 1.60))
                if cls != "gunshot":
                    x = np.roll(x, int(rng.integers(-3200, 3201)))
                elif rng.random() < 0.35:
                    x = apply_random_highpass(x, rng, 200.0, 550.0)
                if rec_train["ambient_forest"] and cls != "ambient_forest" and rng.random() < 0.40:
                    rm = rec_train["ambient_forest"][int(rng.integers(0, len(rec_train["ambient_forest"])))].astype(np.float32)
                    x = x + rm * float(rng.uniform(0.3, 1.0))
                aug_rec = np.clip(np.round(x), -32768, 32767).astype(np.int16)
                train_features.append(extract_mfcc(aug_rec))
                train_labels.append(label)
            rec_added = max(len(rec_pool), target_rec)

        # 1. Include clean base windows from public datasets (capped at 1600 so all classes get heavy domain aug)
        if len(pool) > 1600:
            pick_idx = rng.choice(len(pool), size=1600, replace=False)
            clean_subset = [pool[int(i)] for i in pick_idx]
        else:
            clean_subset = pool
        for w in clean_subset:
            train_features.append(extract_mfcc(w))
            train_labels.append(label)

        # 2. For gunshot & impulsive hard negatives, add balanced 1:1 impulse windows across ALL positions
        extra_trigger_count = 0
        if cls == "gunshot" and train_gunshot_clips:
            n_trig = 1300
            for _ in range(n_trig):
                clip = train_gunshot_clips[int(rng.integers(0, len(train_gunshot_clips)))]
                onset = int(rng.integers(8000, 13400)) if rng.random() < 0.60 else int(rng.integers(800, 8000))
                w = make_trigger_aligned_window(
                    clip, onset, bg_mix_pool, rng, apply_domain_aug=True
                )
                train_features.append(extract_mfcc(w))
                train_labels.append(label)
            extra_trigger_count = n_trig
        elif cls == "noise_other" and train_impulsive_neg_clips:
            n_trig = 1300
            for _ in range(n_trig):
                clip = train_impulsive_neg_clips[int(rng.integers(0, len(train_impulsive_neg_clips)))]
                onset = int(rng.integers(8000, 13400)) if rng.random() < 0.60 else int(rng.integers(800, 8000))
                w = make_trigger_aligned_window(
                    clip, onset, bg_mix_pool, rng, apply_domain_aug=True
                )
                train_features.append(extract_mfcc(w))
                train_labels.append(label)
            extra_trigger_count = n_trig

        # 3. Fill remaining quota up to target_train_per_class with domain-augmented waveforms
        current_count = rec_added + len(clean_subset) + extra_trigger_count
        needed = max(0, target_train_per_class - current_count)
        for _ in range(needed):
            base_w = pool[int(rng.integers(0, len(pool)))]
            aug_w = augment_waveform(base_w, cls, bg_mix_pool, rng)
            train_features.append(extract_mfcc(aug_w))
            train_labels.append(label)

    # Also add recorded ESP32 val windows to validation set so ModelCheckpoint selects the best on-mic weights
    rec_val_X: List[np.ndarray] = []
    rec_val_y: List[int] = []
    for cls in CLASSES:
        if rec_val[cls]:
            raw_by_split["val"][cls].extend(rec_val[cls])
            for w in rec_val[cls]:
                rec_val_X.append(extract_mfcc(w))
                rec_val_y.append(CLASS_TO_IDX[cls])

    perm = rng.permutation(len(train_features))
    X_train = np.array(train_features, dtype=np.float32)[perm]
    y_train = np.array(train_labels, dtype=np.int32)[perm]

    def build_eval(split_name: str, extra_gun_clips: List[np.ndarray], extra_neg_clips: List[np.ndarray]):
        feats: List[np.ndarray] = []
        labels: List[int] = []
        raw_list: List[np.ndarray] = []
        for cls in CLASSES:
            label = CLASS_TO_IDX[cls]
            for w in raw_by_split[split_name][cls]:
                feats.append(extract_mfcc(w))
                labels.append(label)
                raw_list.append(w)

        # Include deterministic 250ms-wait (onset=12000) validation/test impulse samples in val
        if split_name == "val":
            val_rng = np.random.default_rng(123)
            for clip in extra_gun_clips:
                w = make_trigger_aligned_window(clip, 12000, forest_val_pool, val_rng, use_forest_bg=False)
                feats.append(extract_mfcc(w))
                labels.append(CLASS_TO_IDX["gunshot"])
                raw_list.append(w)
            for clip in extra_neg_clips[:40]:
                w = make_trigger_aligned_window(clip, 12000, forest_val_pool, val_rng, use_forest_bg=False)
                feats.append(extract_mfcc(w))
                labels.append(CLASS_TO_IDX["noise_other"])
                raw_list.append(w)

        return (
            np.array(feats, dtype=np.float32),
            np.array(labels, dtype=np.int32),
            raw_list,
        )

    X_val, y_val, _ = build_eval("val", val_gunshot_clips, val_impulsive_neg_clips)
    X_test, y_test, test_raw = build_eval("test", test_gunshot_clips, test_impulsive_neg_clips)

    assert X_train.shape[1:] == (NUM_FRAMES, NUM_MFCC, 1)
    print(f"Final dataset shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")
    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        test_raw,
        test_gunshot_clips,
        test_impulsive_neg_clips,
        np.array(rec_val_X, dtype=np.float32).reshape(-1, NUM_FRAMES, NUM_MFCC, 1),
        np.array(rec_val_y, dtype=np.int32),
    )


def backup_previous_outputs() -> Path:
    """Copies the current firmware headers + model artifacts into artifacts/backups/<timestamp>/
    so a worse retrain can always be rolled back."""
    import shutil
    from datetime import datetime

    dest = ARTIFACTS_DIR / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    for src in [
        EDGE_FIRMWARE_DIR / "dsp_mfcc.h",
        EDGE_FIRMWARE_DIR / "model_data.h",
        EDGE_FIRMWARE_DIR / "test_vectors.h",
        ARTIFACTS_DIR / "model_int8.tflite",
        ARTIFACTS_DIR / "norm_stats.npz",
        ARTIFACTS_DIR / "metrics.json",
    ]:
        if src.exists():
            shutil.copy2(src, dest / src.name)
    print(f"Backed up previous model + firmware headers to {dest}")
    return dest


def build_dual_pool_mfcc_cnn() -> tf.keras.Model:
    """High-accuracy 4-block Log-Mel (61x32x1) 2D CNN using ONLY the 5 verified static
    TFLite Micro ops (CONV_2D, MAX_POOL_2D, MEAN, FULLY_CONNECTED, SOFTMAX).
    Uses strided Conv1 (low 15.8 KB peak RAM & fast ESP32 latency) and deep MaxPooling2D
    down to (2, 2) before GlobalAveragePooling2D so brief gunshots are NOT diluted."""
    inputs = tf.keras.Input(shape=(NUM_FRAMES, NUM_MFCC, 1), name="logmel_input")
    reg = tf.keras.regularizers.l2(1e-4)

    # Block 1: strides=(2, 1) -> (31, 32, 16) = 15.8 KB -> MaxPool(2, 2) -> (15, 16, 16)
    x = tf.keras.layers.Conv2D(
        16, (3, 3), strides=(2, 1), padding="same", use_bias=False, kernel_regularizer=reg
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    # Block 2 (double conv extracts rich harmonic + transient textures) -> (7, 8, 32)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    # Block 3: MaxPool(3, 2) preserves brief 250ms impulses without REDUCE_MAX -> (2, 4, 64)
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((3, 2))(x)

    # Block 4 -> (2, 2, 96)
    x = tf.keras.layers.Conv2D(96, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((1, 2))(x)

    # GlobalAveragePooling2D averages over just 2x2=4 cells (static MEAN op)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="class_probs")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="esp32_acoustic_guardian_logmel")


def make_specaugment_generator(
    X: np.ndarray, y: np.ndarray, batch_size: int = 32, seed: int = RANDOM_SEED
) -> tf.data.Dataset:
    rng = np.random.default_rng(seed)

    def gen():
        n = len(X)
        while True:
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                b_idx = idx[start : start + batch_size]
                bx = X[b_idx].copy()
                by = y[b_idx]
                for i in range(len(bx)):
                    if rng.random() < 0.60:
                        t0 = int(rng.integers(0, NUM_FRAMES - 7))
                        tw = int(rng.integers(2, 8))
                        bx[i, t0 : t0 + tw, :, :] = 0.0
                    if rng.random() < 0.55:
                        c0 = int(rng.integers(0, NUM_MFCC - 5))
                        cw = int(rng.integers(1, 6))
                        bx[i, :, c0 : c0 + cw, :] = 0.0
                yield bx, by

    return tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(None, NUM_FRAMES, NUM_MFCC, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.int32),
        ),
    )


def eval_tflite(tflite_bytes: bytes, X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    is_int8_in = in_det["dtype"] == np.int8
    is_int8_out = out_det["dtype"] == np.int8

    preds = []
    probs = []
    for i in range(len(X)):
        sample = X[i : i + 1]
        if is_int8_in:
            q = np.round(sample / in_scale + in_zp)
            sample = np.clip(q, -128, 127).astype(np.int8)
        else:
            sample = sample.astype(np.float32)

        interpreter.set_tensor(in_det["index"], sample)
        interpreter.invoke()
        out = interpreter.get_tensor(out_det["index"])[0]
        if is_int8_out:
            out = (out.astype(np.float32) - out_zp) * out_scale
        probs.append(out)
        preds.append(int(np.argmax(out)))

    preds_arr = np.array(preds, dtype=np.int32)
    acc = float(np.mean(preds_arr == y))
    return acc, preds_arr, np.array(probs, dtype=np.float32)


def format_c_bytes(data: bytes, var_name: str) -> str:
    lines = [f"alignas(8) const unsigned char {var_name}[] = {{"]
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        hex_str = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"  {hex_str},")
    lines.append("};")
    lines.append(f"const unsigned int {var_name}_len = {len(data)};")
    return "\n".join(lines)


def format_c_float_array(arr: np.ndarray, var_name: str) -> str:
    vals = ", ".join(f"{float(v):.8f}f" for v in arr.flatten())
    return f"const float {var_name}[{arr.size}] = {{ {vals} }};"


def export_cpp_headers(
    tflite_int8: bytes,
    mfcc_mean: np.ndarray,
    mfcc_std: np.ndarray,
    test_audio_list: List[np.ndarray],
    test_labels_list: List[int],
    test_mfcc_norm_list: List[np.ndarray],
    test_probs: np.ndarray,
) -> None:
    EDGE_FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. dsp_mfcc.h
    dsp_h = EDGE_FIRMWARE_DIR / "dsp_mfcc.h"
    dsp_h.write_text(generate_dsp_mfcc_header_code())
    print(f"Wrote {dsp_h}")

    # 2. model_data.h
    interp = tf.lite.Interpreter(model_content=tflite_int8)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    class_names_c = ", ".join(f'"{c}"' for c in CLASSES)
    model_header = f"""#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <stdint.h>

// Auto-generated by python_training/train_and_export.py
#define GUARDIAN_NUM_CLASSES        {NUM_CLASSES}
#define GUARDIAN_TENSOR_ARENA_SIZE  (52 * 1024)

#define GUARDIAN_INPUT_SCALE        {float(in_scale):.10f}f
#define GUARDIAN_INPUT_ZERO_POINT   ({int(in_zp)})
#define GUARDIAN_OUTPUT_SCALE       {float(out_scale):.10f}f
#define GUARDIAN_OUTPUT_ZERO_POINT  ({int(out_zp)})

static const char* const GUARDIAN_CLASSES[GUARDIAN_NUM_CLASSES] = {{ {class_names_c} }};

// Training-set per-MFCC normalization statistics (13 coefficients)
{format_c_float_array(mfcc_mean, "GUARDIAN_MFCC_MEAN")}
{format_c_float_array(mfcc_std, "GUARDIAN_MFCC_STD")}

// Quantized int8 TFLite FlatBuffer ({len(tflite_int8)} bytes)
{format_c_bytes(tflite_int8, "g_model")}

#endif  // MODEL_DATA_H
"""
    model_h = EDGE_FIRMWARE_DIR / "model_data.h"
    model_h.write_text(model_header)
    print(f"Wrote {model_h} ({len(tflite_int8)} bytes)")

    # 3. test_vectors.h
    n_vec = len(test_labels_list)
    parts = [
        "#ifndef TEST_VECTORS_H",
        "#define TEST_VECTORS_H",
        "",
        "#include <stdint.h>",
        "",
        "// Auto-generated by python_training/train_and_export.py",
        "// Includes 1 held-out sample per class (gunshot vector is 250ms-tail trigger-aligned).",
        f"#define GUARDIAN_NUM_TEST_VECTORS {n_vec}",
        "",
        f"const int32_t GUARDIAN_TEST_LABELS[{n_vec}] = {{ "
        + ", ".join(str(int(x)) for x in test_labels_list)
        + " };",
        "",
        f"const float GUARDIAN_TEST_EXPECTED_PROBS[{n_vec}][{NUM_CLASSES}] = {{",
    ]
    for i in range(n_vec):
        row = ", ".join(f"{float(p):.5f}f" for p in test_probs[i])
        parts.append(f"  {{ {row} }},")
    parts.append("};")
    parts.append("")
    # First 13 normalized MFCCs of frame 30 (for direct DSP sanity check)
    parts.append(f"const float GUARDIAN_TEST_EXPECTED_MFCC_MID[{n_vec}][{NUM_MFCC}] = {{")
    for i in range(n_vec):
        row = ", ".join(f"{float(v):.5f}f" for v in test_mfcc_norm_list[i][30, :])
        parts.append(f"  {{ {row} }},")
    parts.append("};")
    parts.append("")
    parts.append(f"const int16_t GUARDIAN_TEST_AUDIO[{n_vec}][{WINDOW_SAMPLES}] = {{")
    for i in range(n_vec):
        parts.append("  {")
        arr = test_audio_list[i]
        for j in range(0, len(arr), 20):
            chunk = ", ".join(str(int(v)) for v in arr[j : j + 20])
            parts.append(f"    {chunk},")
        parts.append("  },")
    parts.append("};")
    parts.append("")
    parts.append("#endif  // TEST_VECTORS_H")

    test_h = EDGE_FIRMWARE_DIR / "test_vectors.h"
    test_h.write_text("\n".join(parts) + "\n")
    print(f"Wrote {test_h} ({n_vec} vectors)")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train, quantize and export the Acoustic Guardian model.")
    parser.add_argument("--no-export", action="store_true",
                        help="Train and evaluate only; do NOT overwrite firmware headers")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        test_raw,
        test_gunshot_clips,
        test_impulsive_neg_clips,
        X_recval, y_recval,
    ) = build_datasets(target_train_per_class=4500)

    # Back up the previous model BEFORE norm_stats.npz / tflite files get overwritten
    backup_dir = backup_previous_outputs()

    # Per-MFCC-coefficient mean & std computed ONLY on training set
    mfcc_mean = np.mean(X_train, axis=(0, 1, 3)).astype(np.float32)  # (13,)
    mfcc_std = np.maximum(np.std(X_train, axis=(0, 1, 3)), 1e-4).astype(np.float32)  # (13,)

    def standardize(x: np.ndarray) -> np.ndarray:
        return (x - mfcc_mean[None, None, :, None]) / mfcc_std[None, None, :, None]

    X_train_n = standardize(X_train)
    X_val_n = standardize(X_val)
    X_test_n = standardize(X_test)

    np.savez(ARTIFACTS_DIR / "norm_stats.npz", mfcc_mean=mfcc_mean, mfcc_std=mfcc_std)

    model = build_dual_pool_mfcc_cnn()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_keras_path = ARTIFACTS_DIR / "best_model.keras"

    class MacroF1Checkpoint(tf.keras.callbacks.Callback):
        """Saves best weights by unweighted macro-F1 across all 4 classes so minority
        validation classes (chainsaw) are weighted equally to gunshot & noise_other."""
        def __init__(self, X_v, y_v, filepath):
            super().__init__()
            self.X_v = X_v
            self.y_v = y_v
            self.filepath = str(filepath)
            self.best_score = -1.0

        def on_epoch_end(self, epoch, logs=None):
            preds = np.argmax(self.model.predict(self.X_v, batch_size=128, verbose=0), axis=1)
            f1s = []
            for c in range(NUM_CLASSES):
                tp = int(np.sum((preds == c) & (self.y_v == c)))
                fp = int(np.sum((preds == c) & (self.y_v != c)))
                fn = int(np.sum((preds != c) & (self.y_v == c)))
                denom = 2 * tp + fp + fn
                f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
            macro_f1 = float(np.mean(f1s))
            if logs is not None:
                logs["val_macro_f1"] = macro_f1
            if macro_f1 > self.best_score:
                print(f" — val_macro_f1 improved {self.best_score:.4f} -> {macro_f1:.4f} (per-class F1={[round(v,3) for v in f1s]}), saving model")
                self.best_score = macro_f1
                self.model.save(self.filepath)

    callbacks = [
        MacroF1Checkpoint(X_val_n, y_val, best_keras_path),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=18,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    batch_size = 48
    steps_per_epoch = int(np.ceil(len(X_train_n) / batch_size))
    train_ds = make_specaugment_generator(X_train_n, y_train, batch_size=batch_size)

    # Slight boost to chainsaw recall so diverse unseen electric/2-stroke chainsaws always trigger cleanly
    class_weights = {0: 1.0, 1: 1.35, 2: 1.05, 3: 0.90}

    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val_n, y_val),
        epochs=75,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    best_model = tf.keras.models.load_model(str(best_keras_path))
    _, val_acc = best_model.evaluate(X_val_n, y_val, verbose=0)
    test_preds_f32 = np.argmax(best_model.predict(X_test_n, verbose=0), axis=1)
    test_acc_f32 = float(np.mean(test_preds_f32 == y_test))
    print(f"\n[Float32] Val Acc: {val_acc:.4f} | Test Acc: {test_acc_f32:.4f}")

    # Export SavedModel (100% static ops: CONV_2D, MAX_POOL_2D, MEAN, REDUCE_MAX, CONCATENATION, FC, SOFTMAX)
    with tempfile.TemporaryDirectory() as saved_dir:
        best_model.export(saved_dir)

        conv_f32 = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        tflite_f32 = conv_f32.convert()
        (ARTIFACTS_DIR / "model_float32.tflite").write_bytes(tflite_f32)

        rng = np.random.default_rng(RANDOM_SEED)
        rep_indices = rng.choice(len(X_train_n), size=min(500, len(X_train_n)), replace=False)

        def representative_dataset():
            for idx in rep_indices:
                yield [X_train_n[idx : idx + 1].astype(np.float32)]

        conv_int8 = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_int8.representative_dataset = representative_dataset
        conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv_int8.inference_input_type = tf.int8
        conv_int8.inference_output_type = tf.int8
        tflite_int8 = conv_int8.convert()
        (ARTIFACTS_DIR / "model_int8.tflite").write_bytes(tflite_int8)

    test_acc_int8, test_preds_int8, test_probs_int8 = eval_tflite(tflite_int8, X_test_n, y_test)
    val_acc_int8, _, _ = eval_tflite(tflite_int8, X_val_n, y_val)

    print(
        f"[Int8 TFLite] Size: {len(tflite_int8)} bytes ({len(tflite_int8)/1024:.1f} KB) | "
        f"Val Acc: {val_acc_int8:.4f} | Test Acc: {test_acc_int8:.4f}"
    )

    print("\nInt8 TFLite Classification Report (Held-Out Test Set):")
    print(classification_report(y_test, test_preds_int8, target_names=CLASSES, digits=4))
    cm = confusion_matrix(y_test, test_preds_int8)
    print("Int8 Confusion Matrix (rows=true, cols=pred):")
    print(cm)

    # Benchmark ESP32 Path-A 16-frame (256ms-tail) trigger-aligned gunshots & impulsive negatives
    # Both clean-band and speaker-simulated (350 Hz HPF + pink/white breadboard noise)
    sim_rng = np.random.default_rng(999)
    trig_gun_raw = [
        make_trigger_aligned_window(c, 11904, [], sim_rng, use_forest_bg=False, apply_domain_aug=False)
        for c in test_gunshot_clips
    ]
    trig_gun_X = standardize(np.array([extract_mfcc(w) for w in trig_gun_raw], dtype=np.float32))
    trig_gun_y = np.full(len(trig_gun_raw), CLASS_TO_IDX["gunshot"], dtype=np.int32)
    trig_gun_acc, _, trig_gun_probs = eval_tflite(tflite_int8, trig_gun_X, trig_gun_y)

    trig_gun_spk_raw = [
        make_trigger_aligned_window(c, 11904, [], sim_rng, use_forest_bg=False, apply_domain_aug=True)
        for c in test_gunshot_clips
    ]
    trig_gun_spk_X = standardize(np.array([extract_mfcc(w) for w in trig_gun_spk_raw], dtype=np.float32))
    trig_gun_spk_acc, _, trig_gun_spk_probs = eval_tflite(tflite_int8, trig_gun_spk_X, trig_gun_y)

    trig_neg_raw = [
        make_trigger_aligned_window(c, 11904, [], sim_rng, use_forest_bg=False, apply_domain_aug=True)
        for c in test_impulsive_neg_clips
    ]
    trig_neg_X = standardize(np.array([extract_mfcc(w) for w in trig_neg_raw], dtype=np.float32))
    trig_neg_y = np.full(len(trig_neg_raw), CLASS_TO_IDX["noise_other"], dtype=np.int32)
    _, trig_neg_preds, _ = eval_tflite(tflite_int8, trig_neg_X, trig_neg_y)
    trig_neg_fp_rate = float(np.mean(trig_neg_preds == CLASS_TO_IDX["gunshot"]))

    print(
        f"\n[ESP32 Path-A 16-Frame (256ms-Tail) Trigger Benchmark]\n"
        f"  Gunshot Recall (full-band at t=744ms)       : {trig_gun_acc*100:.1f}% "
        f"(mean P(gunshot)={np.mean(trig_gun_probs[:, 2])*100:.1f}%)\n"
        f"  Gunshot Recall (speaker-HPF+noise at 744ms) : {trig_gun_spk_acc*100:.1f}% "
        f"(mean P(gunshot)={np.mean(trig_gun_spk_probs[:, 2])*100:.1f}%)\n"
        f"  Clap/Firework/Thunder False-Gunshot Rate    : {trig_neg_fp_rate*100:.1f}%"
    )

    # On-mic held-out validation: last 20% of each of YOUR recordings (never trained on)
    onmic = {}
    if len(y_recval) > 0:
        X_recval_n = standardize(X_recval)
        rec_acc, rec_preds, rec_probs = eval_tflite(tflite_int8, X_recval_n, y_recval)
        gun_i, saw_i = CLASS_TO_IDX["gunshot"], CLASS_TO_IDX["chainsaw"]
        neg_mask = (y_recval != gun_i) & (y_recval != saw_i)
        false_alert = (
            ((rec_preds == gun_i) & (rec_probs[:, gun_i] >= 0.80))
            | ((rec_preds == saw_i) & (rec_probs[:, saw_i] >= 0.78))
        ) & neg_mask
        print("\n[On-Mic Held-Out Validation] (last 20% of each data/recorded/ WAV)")
        for cls in CLASSES:
            m = y_recval == CLASS_TO_IDX[cls]
            if np.any(m):
                acc_c = float(np.mean(rec_preds[m] == CLASS_TO_IDX[cls]))
                onmic[cls] = {"windows": int(np.sum(m)), "accuracy": acc_c}
                print(f"  {cls:<15}: {acc_c*100:5.1f}% ({int(np.sum(m))} windows)")
        if np.any(neg_mask):
            fa_rate = float(np.sum(false_alert) / np.sum(neg_mask))
            onmic["non_threat_false_alert_rate"] = fa_rate
            print(f"  Non-threat windows that would alert (model only): {fa_rate*100:.1f}%")
        onmic["overall_accuracy"] = float(rec_acc)
    else:
        print("\n[On-Mic Held-Out Validation] No data/recorded/ WAVs found - record some with record_from_esp32.py")

    if args.no_export:
        print("\n--no-export set: firmware headers NOT changed. Artifacts saved for inspection.")
        print(f"(Previous model kept in {backup_dir})")
        return

    # Select 4 high-confidence held-out test vectors (including 250ms trigger-aligned gunshot)
    vec_audio: List[np.ndarray] = []
    vec_labels: List[int] = []
    vec_mfcc_norm: List[np.ndarray] = []
    for cls_idx in range(NUM_CLASSES):
        if cls_idx == CLASS_TO_IDX["gunshot"] and trig_gun_raw:
            best_i = int(np.argmax(trig_gun_probs[:, cls_idx]))
            vec_audio.append(trig_gun_raw[best_i])
            vec_labels.append(cls_idx)
            vec_mfcc_norm.append(trig_gun_X[best_i, ..., 0])
        else:
            idxs = np.where((y_test == cls_idx) & (test_preds_int8 == cls_idx))[0]
            if len(idxs) > 0:
                pick = int(idxs[int(np.argmax(test_probs_int8[idxs, cls_idx]))])
            else:
                pick = int(np.where(y_test == cls_idx)[0][0])
            vec_audio.append(test_raw[pick])
            vec_labels.append(cls_idx)
            vec_mfcc_norm.append(X_test_n[pick, ..., 0])

    _, _, vec_probs = eval_tflite(
        tflite_int8,
        np.array(vec_mfcc_norm, dtype=np.float32)[..., np.newaxis],
        np.array(vec_labels, dtype=np.int32),
    )

    np.savez(
        ARTIFACTS_DIR / "esp32_test_samples.npz",
        raw_audio=np.array(vec_audio, dtype=np.int16),
        labels=np.array(vec_labels, dtype=np.int32),
        mfcc_norm=np.array(vec_mfcc_norm, dtype=np.float32),
        expected_probs=vec_probs,
    )

    export_cpp_headers(
        tflite_int8,
        mfcc_mean,
        mfcc_std,
        vec_audio,
        vec_labels,
        vec_mfcc_norm,
        vec_probs,
    )

    metrics = {
        "classes": CLASSES,
        "float32_val_acc": float(val_acc),
        "float32_test_acc": float(test_acc_f32),
        "int8_val_acc": float(val_acc_int8),
        "int8_test_acc": float(test_acc_int8),
        "trigger_250ms_gunshot_recall": float(trig_gun_acc),
        "trigger_250ms_impulsive_neg_fp_rate": float(trig_neg_fp_rate),
        "model_int8_bytes": len(tflite_int8),
        "model_float32_bytes": len(tflite_f32),
        "confusion_matrix_int8": cm.tolist(),
        "classification_report_int8": classification_report(
            y_test, test_preds_int8, target_names=CLASSES, output_dict=True
        ),
        "epochs_trained": len(history.history["loss"]),
        "onmic_heldout": onmic,
        "backup_of_previous_model": str(backup_dir),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved metrics & artifacts to {ARTIFACTS_DIR}")
    print(f"Previous model backed up in {backup_dir} - to roll back, copy its 3 .h files into firmware/edge_node/")


if __name__ == "__main__":
    main()
