# ESP32 Acoustic Guardian: Multi-Node TinyML Conservation Network

**Project:** Poaching (gunshot) and illegal logging (chainsaw) detection in a green patch using acoustic sensing and on-device TinyML, plus passive bird-activity monitoring (UN SDG 15: Life on Land & SDG 13: Climate Action).

---

## 1. System Overview

```text
  [Edge Node 1: ZONE_NORTH]                    [Edge Node 2: ZONE_LAKE]
  ESP32 + INMP441 mic                          ESP32 + INMP441 mic
  16 kHz audio -> trigger gates                16 kHz audio -> trigger gates
  -> 32-band Log-Mel (61x32) -> int8 CNN       -> 32-band Log-Mel (61x32) -> int8 CNN
  -> physics safety checks                     -> physics safety checks
  -> 3 s WAV evidence clip                     -> 3 s WAV evidence clip
            \                                         /
             \------ ESP-NOW (2.4 GHz, no router) ---/
                     (Node 2 can relay via Node 1)
                                 |
                                 v
                    [Node 3: Central Gateway]
                    - Node health table (ONLINE / OFFLINE > 90 s)
                    - 2-node confirmation + approximate location
                    - Web dashboard + 3 s WAV playback
                    - Telegram Bot alerts
```

### What each part does
| Feature | Where | Summary |
|---|---|---|
| Threat classifier | `edge_node.ino`, `dsp_mfcc.h`, `model_data.h` | 4 classes: `ambient_forest`, `chainsaw`, `gunshot`, `noise_other`. 5-layer int8 CNN (~101 KB, 52 KB tensor arena). |
| Trigger gates | `edge_node.ino` | **Path A** (impulse, for gunshots): waits 16 frames (~256 ms) for the echo tail, then classifies. **Path B** (every 0.5 s when loud, for chainsaws). |
| Physics safety checks | `edge_node.ino` → `analyzeRingPhysics()` | Rejects talking, fan/AC hum, short clicks and silent gaps before an alert is sent (`[GUARD] Rejected ...` in Serial Monitor). |
| Confirmation rules | `edge_node.ino` | Gunshot: ≥ 80% + physics checks (one strong impulse can fire straight away). Chainsaw: ≥ 78% in **2 consecutive windows** (≈ 1 s). 6 s cooldown per threat type. |
| Bird activity score | `dsp_mfcc.h` → `computeBirdBandRatio()` | Share of sound energy in the 2–8 kHz bird band (0–100), smoothed and sent every 30 s. |
| Mesh relay | `edge_node.ino` | Nodes forward each other's packets to the gateway (hop count shown on dashboard). |
| 3 s evidence clip | `edge_node.ino` → gateway `/latest_alert.wav` | 1 s before + 2 s after the alert, 8 kHz 16-bit mono, auto-gained, sent as 240 × 200-byte ESP-NOW chunks. |
| 2-node location | `gateway_node.ino` | If both nodes report the same threat within 5 s → `CONFIRMED MULTI-NODE CRITICAL` with an **approximate** position from the loudness ratio. |

> [!NOTE]
> The location estimate is approximate. The "Δt" shown is the gap between when the gateway *received* the two alerts, which mostly reflects detection and radio delays rather than when the sound reached each mic. The loudness ratio is what gives the useful "which side" estimate.

---

## 2. Hardware Wiring

### Edge nodes (2× ESP32 DevKit V1 + 2× INMP441)
| INMP441 pin | ESP32 pin | Notes |
|---|---|---|
| `VDD` | `3.3V` | **Not 5V.** Add a 100 nF ceramic capacitor across VDD & GND. |
| `GND` | `GND` | Keep jumper wires short (< 10 cm). |
| `L/R` | `GND` | Selects the left I2S channel. |
| `SD` | `GPIO 33` | I2S data |
| `WS` | `GPIO 25` | I2S word select / LRCLK |
| `SCK` | `GPIO 32` | I2S bit clock |

Audio is read as 32-bit I2S samples and shifted **`>> 13`** (chosen so close-range talking doesn't clip). `mic_recorder.ino` uses the same shift so training recordings match.

### Gateway (1× ESP32 DevKit V1)
| Peripheral | ESP32 pin | Notes |
|---|---|---|
| Alert LED | `GPIO 2` | Built-in LED |
| Active buzzer *(optional)* | `GPIO 26` | `#define ENABLE_BUZZER 1` |
| SSD1306 OLED *(optional)* | `SDA = 21`, `SCL = 22` | Uncomment `#define ENABLE_OLED 1`; install `Adafruit_SSD1306` + `Adafruit_GFX` |

---

## 3. Project Structure

```text
esp32-acoustic-guardian/
├── README.md
├── docs/
│   └── TEST_PROTOCOL.md          # Repeatable hardware tests (false alarms, detection vs distance, ...)
├── firmware/
│   ├── edge_node/
│   │   ├── edge_node.ino         # I2S capture, triggers, TinyML, safety checks, ESP-NOW, relay, WAV clip
│   │   ├── dsp_mfcc.h            # C++ Log-Mel features (matches Python 1-to-1) + bird-band score
│   │   ├── model_data.h          # int8 TFLite model + normalisation/quantisation constants (generated)
│   │   └── test_vectors.h        # Boot self-test audio + expected outputs (generated)
│   ├── gateway_node/
│   │   └── gateway_node.ino      # ESP-NOW receiver, correlation, dashboard, WAV endpoint, Telegram
│   └── mic_recorder/
│       └── mic_recorder.ino      # Streams raw mic audio over USB for recording training data
├── python_training/
│   ├── requirements.txt
│   ├── dsp_reference.py          # Python feature extraction (reference for dsp_mfcc.h) + header generator
│   ├── prepare_data.py           # Builds the curated dataset from ESC-50 / UrbanSound8K / HuggingFace
│   ├── expand_dataset.py         # Adds AudioSet / FSD50K clips
│   ├── record_from_esp32.py      # Guided ~11 min recording session from your own mic
│   ├── evaluate_recordings.py    # Measures a model on your own recordings
│   └── train_and_export.py       # Trains, quantises, backs up the old model, exports headers
├── data/                         # curated/, recorded/<class>/, splits/manifest.csv
└── artifacts/                    # model files, metrics.json, onmic_eval.json, backups/<timestamp>/
```

---

## 4. Flashing the Firmware (Arduino IDE)

### Libraries
1. **Board package:** `esp32` by Espressif Systems (tested with core 3.x / ESP-IDF 5.x).
2. **Edge nodes:** `Chirale_TensorFlowLite` **v2.0.0** (Library Manager).
3. **Gateway:** built-in `WiFi`, `WebServer`, `HTTPClient`, `WiFiClientSecure`, `esp_now` (+ optional OLED libraries).

### Step 1: Gateway first
1. Open `firmware/gateway_node/gateway_node.ino`.
2. Fill in `WIFI_SSID` / `WIFI_PASSWORD` and optionally `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`.
   Without a router, it starts a fallback access point **`AcousticGuardian-GW` / `guardian123`** → dashboard at `http://192.168.4.1`.
3. Upload, open Serial Monitor (115200) and note:
   ```text
   [PAIRING] Gateway MAC Address : AA:BB:CC:DD:EE:FF
   [PAIRING] Active Wi-Fi Channel: 1
   ```

### Step 2: Edge nodes
1. Open `firmware/edge_node/edge_node.ino` via **File → Open** (so the `.h` files load with it).
2. Edit the config block:
   - Node 1: `#define NODE_ID 1`, `#define ZONE_NAME "ZONE_NORTH"`
   - Node 2: `#define NODE_ID 2`, `#define ZONE_NAME "ZONE_LAKE"`
   - `GATEWAY_MAC` = gateway MAC (or leave `FF:FF:FF:FF:FF:FF` broadcast)
   - `ESPNOW_WIFI_CHANNEL` = gateway channel (or set `GATEWAY_WIFI_SSID` for auto-detect)
3. Upload. On boot, the self-test should print `4/4 PASSED`.

### Step 3: Multi-hop relay demo (optional)
Flash Node 1 normally and note its printed MAC. On Node 2, paste it into `RELAY_NEIGHBOR_MAC` and set `#define FORCE_RELAY_ONLY_TEST 1`. Node 2's packets will then appear on the dashboard as **Relayed via N1 (Hop 1)**.

### Serial Monitor quick reference (edge node)
| Line | Meaning |
|---|---|
| `[ML IMPULSE ...]` / `[ML WINDOW ...]` | A classification ran, with all 4 class probabilities |
| `[GUARD] Rejected ...` | Model suggested a threat but the physics checks blocked it (likely talking, hum or a click) |
| `>>> ALERT TX` | Alert sent to the gateway |
| `[WAV] Recording 2.0 s post-trigger audio...` | Capturing the after-sound for the evidence clip |
| `[WAV TX] Streamed 3.0s clip ...` | Evidence clip sent |
| `[HEARTBEAT] bgRms=... birdIndex=...` | 30 s health update |

---

## 5. Improving Accuracy With Your Own Recordings (recommended)

The model was mostly trained on internet clips. Recording through **your own mic in your own room** is the most effective way to cut false alarms and improve detection.

```bash
cd esp32-acoustic-guardian
python3 -m venv .venv && .venv/bin/pip install -r python_training/requirements.txt
```

1. **Flash** `firmware/mic_recorder/mic_recorder.ino` to an edge node. **Close the Arduino Serial Monitor.**
2. **Record** the guided session (14 scenarios, ~11 min; resumable and skips what's already done):
   ```bash
   .venv/bin/python python_training/record_from_esp32.py          # guided session
   .venv/bin/python python_training/record_from_esp32.py --list   # see progress
   ```
   It covers quiet room, fan/AC, bird audio, normal and loud talking, claps/taps, doors/drops, music/TV, and chainsaw and gunshot clips from your phone at 1 m, 3 m and with variety. Use **different** threat videos from the ones you'll use in testing.
3. **Check the current model on the new recordings** (this is a fair, unseen test):
   ```bash
   .venv/bin/python python_training/evaluate_recordings.py
   ```
4. **Retrain** (takes a while; the previous model and headers are backed up automatically to `artifacts/backups/<timestamp>/`):
   ```bash
   .venv/bin/python python_training/train_and_export.py              # trains + overwrites firmware headers
   .venv/bin/python python_training/train_and_export.py --no-export  # trains + evaluates only
   ```
   The training log ends with an **On-Mic Held-Out Validation** section (the last 20% of each of your recordings, never trained on).
5. **Re-flash** `edge_node.ino` and run the tests in [`docs/TEST_PROTOCOL.md`](docs/TEST_PROTOCOL.md).

To roll back, copy `dsp_mfcc.h`, `model_data.h` and `test_vectors.h` from the backup folder into `firmware/edge_node/`.

### Building the base dataset from scratch (only if needed)
```bash
.venv/bin/python python_training/prepare_data.py --esc50-dir /path/to/ESC-50 --us8k-dir /path/to/UrbanSound8K
# or
.venv/bin/python python_training/prepare_data.py --download-hf
.venv/bin/python python_training/expand_dataset.py   # optional AudioSet / FSD50K additions
```

---

## 6. Bird Activity Score

Most songbirds call in the **2–8 kHz** range, while wind, traffic, engines and chainsaws sit mostly below 2 kHz. During quiet listening (paused for 3 s after any threat), the edge node computes:

$$\text{score} = \frac{\text{energy in } 2\text{–}8\text{ kHz}}{\text{energy in } 62.5\text{ Hz–}8\text{ kHz}} \times 100$$

It's smoothed (`0.95 × old + 0.05 × new`) and shown per zone on the dashboard: **≥ 55** rich bird activity, **25–54** moderate, **< 25** quiet / low-frequency dominated. It's an activity indicator, not a species count.

---

## 7. Gateway Endpoints

| URL | Purpose |
|---|---|
| `/` | Live dashboard: node health, bird score, hop badges, location banner, event log, audio player |
| `/api/status` | JSON status used by the dashboard |
| `/latest_alert.wav` | Latest 3 s evidence clip (8 kHz, 16-bit mono WAV) |

Telegram messages are sent after the evidence clip arrives (or after 4 s at most), so the HTTPS request never blocks incoming ESP-NOW audio.
