"""Records real 16 kHz mono WAV training data directly from your ESP32 + INMP441
running firmware/mic_recorder/mic_recorder.ino over USB Serial (921600 baud).

Saves clips into data/recorded/<class>/esp32_<class>_<scenario>_<timestamp>.wav, which
python_training/train_and_export.py automatically picks up for on-mic fine-tuning.

Usage:
  Guided ~12-minute session (14 scenarios, resumable - already-recorded scenarios are skipped):
    .venv/bin/python python_training/record_from_esp32.py

  Show the plan and what's already recorded:
    .venv/bin/python python_training/record_from_esp32.py --list

  Re-record everything (ignore existing files):
    .venv/bin/python python_training/record_from_esp32.py --redo

  Single ad-hoc recording:
    .venv/bin/python python_training/record_from_esp32.py --class gunshot --seconds 30 --tag extra
"""

import argparse
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf

from dsp_reference import CLASSES, PROJECT_ROOT, SAMPLE_RATE

SYNC_HEADER = b"\xAA\x55\xAA\x55"
FRAME_LEN = 256
FRAME_BYTES = FRAME_LEN * 2
BAUD_RATE = 921600
DATA_RECORDED_DIR = PROJECT_ROOT / "data" / "recorded"


@dataclass
class Scenario:
    target_class: str
    tag: str
    seconds: int
    instructions: str


# ~12 minutes total. Non-threat sounds are recorded deliberately (talking, clapping, doors, fans)
# because those are exactly what caused false alarms in live testing.
RECORDING_PLAN: List[Scenario] = [
    # --- Background / non-threat (label: ambient_forest) ---
    Scenario("ambient_forest", "quiet_room", 60,
             "Stay silent. Normal room, no fan. Don't touch the board or wires."),
    Scenario("ambient_forest", "fan_ac", 45,
             "Turn ON a fan or AC near the mic. Stay silent."),
    Scenario("ambient_forest", "birds_phone", 45,
             "Play forest / bird-song audio from your phone ~1 m away at normal volume."),
    # --- Human & household sounds (label: noise_other) ---
    Scenario("noise_other", "speech_normal", 60,
             "Talk normally ~0.5-1 m from the mic: read something aloud, count, chat. Include words like 'pop', 'tap', 'bang', 'check'."),
    Scenario("noise_other", "speech_loud", 45,
             "Talk LOUDLY / shout / laugh / cough close to the mic (~30 cm). Vary your voice."),
    Scenario("noise_other", "claps_taps", 45,
             "Clap, snap fingers, tap and knock on the desk, click a pen. Leave ~1 s gaps."),
    Scenario("noise_other", "doors_drops", 45,
             "Close doors, drop a book or bag, move a chair, walk around, put a cup down hard."),
    Scenario("noise_other", "media_phone", 45,
             "Play music, a TV show / podcast, or traffic sounds from your phone ~1 m away."),
    # --- Threat: chainsaw ---
    Scenario("chainsaw", "phone_1m", 45,
             "Play chainsaw videos from your phone ~1 m from the mic. Switch videos midway if you can."),
    Scenario("chainsaw", "phone_3m", 45,
             "Same, but phone ~3 m away (or lower the volume a lot)."),
    Scenario("chainsaw", "variety", 45,
             "Different chainsaws: electric, petrol, idling vs cutting, hand saw. ~1-2 m away."),
    # --- Threat: gunshot ---
    Scenario("gunshot", "phone_1m", 45,
             "Play gunshot videos ~1 m away. Prefer SINGLE shots with ~2 s gaps between them."),
    Scenario("gunshot", "phone_3m", 45,
             "Same, but phone ~3 m away (or much lower volume)."),
    Scenario("gunshot", "variety", 45,
             "Different guns: rifle, shotgun, pistol, distant outdoor shots with echo. ~1-2 m away."),
]


def existing_recordings(target_class: str, tag: str) -> List[Path]:
    cls_dir = DATA_RECORDED_DIR / target_class
    if not cls_dir.exists():
        return []
    pattern = re.compile(rf"^esp32_{re.escape(target_class)}_{re.escape(tag)}_\d{{8}}_\d{{6}}\.wav$")
    return sorted(p for p in cls_dir.glob("*.wav") if pattern.match(p.name))


def find_esp32_port() -> Optional[str]:
    import serial.tools.list_ports

    ports = list(serial.tools.list_ports.comports())
    preferred = ("usbserial", "SLAB_USBtoUART", "wchusbserial", "usbmodem", "ttyUSB", "ttyACM")
    for p in ports:
        if any(k in p.device for k in preferred):
            return p.device
    return ports[0].device if ports else None


def read_exact(ser, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError("Serial read timed out. Make sure mic_recorder.ino is flashed and Serial Monitor is CLOSED.")
        buf.extend(chunk)
    return bytes(buf)


def sync_to_header(ser) -> None:
    window = bytearray()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        b = ser.read(1)
        if not b:
            continue
        window.extend(b)
        if len(window) > 4:
            del window[0]
        if bytes(window) == SYNC_HEADER:
            return
    raise TimeoutError("Timed out waiting for ESP32 audio sync header. Is mic_recorder.ino flashed? Close Arduino Serial Monitor first!")


def quality_check(audio: np.ndarray, target_class: str) -> List[str]:
    """Returns human-readable warnings about a recording (wiring faults, clipping, too quiet)."""
    warnings = []
    x = audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = int(np.max(np.abs(audio)))
    clip_frac = float(np.mean(np.abs(audio) >= 32700))
    zero_frac = float(np.mean(audio == 0))

    if rms < 5.0 or zero_frac > 0.5:
        warnings.append("Almost no signal - check INMP441 wiring (SD=33, WS=25, SCK=32, L/R=GND, VDD=3.3V).")
    if clip_frac > 0.01:
        warnings.append(f"{clip_frac * 100:.1f}% of samples are clipped - move the sound source further away or lower the volume.")
    if target_class in ("chainsaw", "gunshot") and peak < 2000:
        warnings.append(f"Threat sound is very quiet (peak={peak}). Turn the volume up or move closer, unless this is the far-distance scenario.")
    return warnings


def record_clip(port: str, target_class: str, seconds: int, tag: str) -> Path:
    import serial

    out_dir = DATA_RECORDED_DIR / target_class
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"esp32_{target_class}_{tag}_{ts}.wav"

    total_frames = int(round((seconds * SAMPLE_RATE) / FRAME_LEN))
    frames = []

    print(f"\n[REC] Connecting to {port} @ {BAUD_RATE} baud...")
    with serial.Serial(port, BAUD_RATE, timeout=3.0) as ser:
        time.sleep(0.4)
        ser.reset_input_buffer()
        sync_to_header(ser)

        print(f"[REC] Recording {seconds}s of '{target_class}/{tag}' - go!")
        t_start = time.time()
        clipped_frames = 0

        for idx in range(total_frames):
            if idx > 0:
                hdr = read_exact(ser, 4)
                if hdr != SYNC_HEADER:
                    sync_to_header(ser)
            payload = read_exact(ser, FRAME_BYTES)
            samples = np.frombuffer(payload, dtype="<i2")
            frames.append(samples)

            if int(np.max(np.abs(samples))) >= 32700:
                clipped_frames += 1

            # Live RMS / peak meter every ~256 ms (16 frames)
            if (idx + 1) % 16 == 0 or (idx + 1) == total_frames:
                recent = np.concatenate(frames[-16:]).astype(np.float32)
                rms = float(np.sqrt(np.mean(recent * recent)))
                peak = int(np.max(np.abs(recent)))
                bars = min(30, int(rms / 100.0))
                elapsed = (idx + 1) * FRAME_LEN / float(SAMPLE_RATE)
                sys.stdout.write(
                    f"\r  [{elapsed:4.1f}s / {seconds:2d}s] RMS={rms:6.1f} Peak={peak:5d} |{'#' * bars:<30}|"
                )
                sys.stdout.flush()

        print(f"\n[REC] Done in {time.time() - t_start:.1f}s (clipped frames: {clipped_frames})")

    audio = np.concatenate(frames).astype(np.int16)
    sf.write(str(out_path), audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"[SAVED] {out_path.relative_to(PROJECT_ROOT)} ({len(audio) / SAMPLE_RATE:.2f}s)")
    for w in quality_check(audio, target_class):
        print(f"  [WARN] {w}")
    return out_path


def print_plan() -> None:
    total = sum(s.seconds for s in RECORDING_PLAN)
    print(f"Recording plan: {len(RECORDING_PLAN)} scenarios, {total // 60} min {total % 60} s total\n")
    print(f"  {'#':>2}  {'class':<15} {'scenario':<14} {'sec':>4}  status")
    for i, s in enumerate(RECORDING_PLAN, 1):
        done = existing_recordings(s.target_class, s.tag)
        status = f"done ({len(done)} file{'s' if len(done) != 1 else ''})" if done else "TODO"
        print(f"  {i:>2}  {s.target_class:<15} {s.tag:<14} {s.seconds:>4}  {status}")


def guided_session(port: str, redo: bool) -> None:
    print("============================================================")
    print("ESP32 INMP441 Guided Training-Data Recorder")
    print("IMPORTANT: Close Arduino IDE's Serial Monitor before starting!")
    print("Put the board where it will actually be used (same table / enclosure).")
    print("============================================================\n")
    print_plan()

    todo = [s for s in RECORDING_PLAN if redo or not existing_recordings(s.target_class, s.tag)]
    if not todo:
        print("\nEverything in the plan is already recorded. Use --redo to record again.")
    for i, s in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {s.target_class} / {s.tag} ({s.seconds}s)")
        print(f"  What to do: {s.instructions}")
        ans = input("  Press ENTER to start, 's' to skip, 'q' to quit: ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            continue
        record_clip(port, s.target_class, s.seconds, s.tag)

    print("\nRecordings are saved under data/recorded/. Next steps:")
    print("  1. Check how the CURRENT model does on them:")
    print("       .venv/bin/python python_training/evaluate_recordings.py")
    print("  2. Retrain with them (old headers are backed up automatically):")
    print("       .venv/bin/python python_training/train_and_export.py")
    print("  3. Evaluate again and compare, then re-flash edge_node.ino.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 16 kHz WAV training data from ESP32 INMP441.")
    parser.add_argument("--port", type=str, default=None, help="Serial port (auto-detected if omitted)")
    parser.add_argument("--class", dest="target_class", choices=CLASSES, default=None, help="Record a single class")
    parser.add_argument("--seconds", type=int, default=30, help="Duration for a single --class recording")
    parser.add_argument("--tag", type=str, default="adhoc", help="Scenario tag for a single --class recording")
    parser.add_argument("--list", action="store_true", help="Show the recording plan and progress, then exit")
    parser.add_argument("--redo", action="store_true", help="Re-record scenarios that already have files")
    args = parser.parse_args()

    if args.list:
        print_plan()
        return

    port = args.port or find_esp32_port()
    if not port:
        print("[ERROR] No USB serial port found. Plug in your ESP32 or specify --port /dev/cu.usbserial-XXXX")
        sys.exit(1)

    if args.target_class:
        tag = re.sub(r"[^a-zA-Z0-9]+", "_", args.tag).strip("_") or "adhoc"
        record_clip(port, args.target_class, args.seconds, tag)
    else:
        guided_session(port, args.redo)


if __name__ == "__main__":
    main()
