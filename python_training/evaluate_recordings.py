"""Evaluates a TFLite int8 model on YOUR real INMP441 recordings in data/recorded/.

Run it before and after retraining to see whether on-mic accuracy actually improved:
    .venv/bin/python python_training/evaluate_recordings.py
    .venv/bin/python python_training/evaluate_recordings.py --model artifacts/backups/<ts>/model_int8.tflite

What it reports (model only - the firmware's extra physics guards are NOT applied here,
so real-device false alarms will be equal or lower):
  - Non-threat recordings (ambient_forest, noise_other): % of 1 s windows the model would flag
    as a threat at firmware thresholds (gunshot >= 0.80, chainsaw >= 0.78). Lower is better.
  - Threat recordings (chainsaw, gunshot): % of ACTIVE windows (where the sound is actually
    playing) classified correctly. Higher is better.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf

from dsp_reference import ARTIFACTS_DIR, CLASSES, PROJECT_ROOT, WINDOW_SAMPLES, extract_mfcc

GUN_THRESH = 0.80    # matches edge_node.ino classify_ring_buffer()
SAW_THRESH = 0.78
STRIDE = WINDOW_SAMPLES // 2
THREATS = ("chainsaw", "gunshot")


def load_model(model_path: Path):
    interp = tf.lite.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp, interp.get_input_details()[0], interp.get_output_details()[0]


def predict(interp, in_det, out_det, mean, std, win):
    feats = extract_mfcc(win)
    feats_n = (feats - mean[None, :, None]) / std[None, :, None]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    q = np.clip(np.round(feats_n / in_scale) + in_zp, -128, 127).astype(np.int8)
    interp.set_tensor(in_det["index"], q[None, ...])
    interp.invoke()
    out = interp.get_tensor(out_det["index"])[0].astype(np.float32)
    return (out - out_zp) * out_scale


def active_windows(samples: np.ndarray, cls: str):
    """Yields 1 s windows where the labelled sound is actually present (skips silent gaps)."""
    n = len(samples)
    starts = list(range(0, n - WINDOW_SAMPLES + 1, STRIDE))
    if not starts:
        return
    wins = [samples[s:s + WINDOW_SAMPLES] for s in starts]
    rms = np.array([np.sqrt(np.mean(w.astype(np.float32) ** 2)) for w in wins])
    peaks = np.array([int(np.max(np.abs(w))) for w in wins])
    loud = float(np.percentile(rms, 90))
    gpk = int(peaks.max())
    for w, r, p in zip(wins, rms, peaks):
        if cls == "gunshot":
            if p >= max(800, int(0.25 * gpk)):
                yield w
        elif cls == "chainsaw":
            if r >= max(160.0, 0.35 * loud):
                yield w
        else:
            if p >= 64:
                yield w


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TFLite model on real data/recorded/ WAVs.")
    parser.add_argument("--model", type=str, default=str(ARTIFACTS_DIR / "model_int8.tflite"))
    parser.add_argument("--norm", type=str, default=None,
                        help="norm_stats.npz (default: next to --model, else artifacts/norm_stats.npz)")
    parser.add_argument("--save", type=str, default=str(ARTIFACTS_DIR / "onmic_eval.json"))
    parser.add_argument("--heldout", action="store_true",
                        help="Only score the last 20%% of each recording (the part train_and_export.py never trains on). "
                             "Use this after retraining for a fair result.")
    args = parser.parse_args()

    model_path = Path(args.model)
    norm_path = Path(args.norm) if args.norm else (model_path.parent / "norm_stats.npz")
    if not norm_path.exists():
        norm_path = ARTIFACTS_DIR / "norm_stats.npz"
    norm = np.load(norm_path)
    mean, std = norm["mfcc_mean"], norm["mfcc_std"]
    interp, in_det, out_det = load_model(model_path)

    rec_dir = PROJECT_ROOT / "data" / "recorded"
    files = sorted(rec_dir.glob("*/*.wav"))
    if not files:
        print(f"No recordings found under {rec_dir}. Run record_from_esp32.py first.")
        return

    print(f"Model: {model_path}\nNorm : {norm_path}")
    if args.heldout:
        print("Scope: HELD-OUT last 20% of each recording only (fair after retraining)\n")
    else:
        print("Scope: FULL recordings. NOTE: if this model was trained on these files, results are optimistic -"
              " use --heldout for a fair score.\n")
    print(f"{'file':<58} {'windows':>7} {'correct':>8} {'false gun':>10} {'false saw':>10}")
    per_class = defaultdict(lambda: {"windows": 0, "correct": 0, "false_gun": 0, "false_saw": 0})
    per_file = []

    for f in files:
        cls = f.parent.name
        if cls not in CLASSES:
            continue
        samples, _ = sf.read(str(f), dtype="int16")
        if samples.ndim > 1:
            samples = samples[:, 0]
        if args.heldout:
            # Mirrors load_recorded_esp32_data(): val part starts 0.5 s after the 80% split point
            samples = samples[int(len(samples) * 0.80) + WINDOW_SAMPLES // 2:]
        stats = {"windows": 0, "correct": 0, "false_gun": 0, "false_saw": 0}
        for w in active_windows(samples, cls):
            p = predict(interp, in_det, out_det, mean, std, w)
            top = int(np.argmax(p))
            stats["windows"] += 1
            if cls in THREATS:
                if CLASSES[top] == cls:
                    stats["correct"] += 1
            else:
                if CLASSES[top] not in THREATS:
                    stats["correct"] += 1
            if cls != "gunshot" and CLASSES[top] == "gunshot" and p[top] >= GUN_THRESH:
                stats["false_gun"] += 1
            if cls != "chainsaw" and CLASSES[top] == "chainsaw" and p[top] >= SAW_THRESH:
                stats["false_saw"] += 1
        for k, v in stats.items():
            per_class[cls][k] += v
        per_file.append({"file": str(f.relative_to(PROJECT_ROOT)), "class": cls, **stats})
        n = max(stats["windows"], 1)
        print(f"{str(f.relative_to(rec_dir)):<58} {stats['windows']:>7} {stats['correct'] / n * 100:>7.1f}% "
              f"{stats['false_gun'] / n * 100:>9.1f}% {stats['false_saw'] / n * 100:>9.1f}%")

    print("\n=== Summary per class ===")
    summary = {}
    for cls in CLASSES:
        s = per_class.get(cls)
        if not s or s["windows"] == 0:
            continue
        n = s["windows"]
        if cls in THREATS:
            line = f"detection rate {s['correct'] / n * 100:5.1f}%"
        else:
            line = (f"non-threat correct {s['correct'] / n * 100:5.1f}% | "
                    f"would-alert gunshot {s['false_gun'] / n * 100:4.1f}% | chainsaw {s['false_saw'] / n * 100:4.1f}%")
        print(f"  {cls:<15} ({n:4d} windows): {line}")
        summary[cls] = {**s, "accuracy": s["correct"] / n}

    neg = [per_class[c] for c in ("ambient_forest", "noise_other") if per_class.get(c, {}).get("windows")]
    if neg:
        tot = sum(s["windows"] for s in neg)
        fa = sum(s["false_gun"] + s["false_saw"] for s in neg)
        print(f"\n  Overall non-threat windows that would trigger an alert (model only): {fa}/{tot} = {fa / tot * 100:.1f}%")
        summary["non_threat_false_alert_rate"] = fa / tot

    out = {"model": str(model_path), "summary": summary, "per_file": per_file}
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(out, indent=2))
    print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
