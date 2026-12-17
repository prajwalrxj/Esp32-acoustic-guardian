# Hardware Test Protocol: Acoustic Guardian

This is a repeatable way to measure how well the real system works. Run it **before and after** retraining so you can show an actual improvement in your report.

Total time: about 1.5 hours (most of it is the unattended false-alarm test).

---

## 0. Setup (do this once per test session)

| Item | Setting |
|---|---|
| Edge node firmware | `firmware/edge_node/edge_node.ino`, `RUN_SELF_TEST` enabled, so check that all 4 vectors **PASS** on boot |
| Gateway firmware | `firmware/gateway_node/gateway_node.ino`, with the dashboard open at `http://192.168.4.1` (or the router IP) |
| Sound source | The same phone at a **fixed volume** for every test (for example 70%). Write it down. |
| Room | Note the room type (bedroom, classroom, outdoors) and whether a fan or AC is on. |
| Logging | Keep Arduino Serial Monitor open on the edge node. Copy the log into a text file after each test. |

Write down the firmware version / date and which model you are testing (`artifacts/metrics.json` → `backup_of_previous_model` shows which model was replaced).

---

## Test A: False alarms (most important)

**Goal:** count alerts when there is **no** threat sound.

| Step | Duration | What to do |
|---|---|---|
| A1 | 30 min | Quiet room, nobody talking. Leave it alone. |
| A2 | 15 min | Normal activity nearby: talking, phone calls, walking, doors. |
| A3 | 15 min | Play music / TV / a podcast from your phone ~1–2 m away. |

Count every `>>> ALERT TX` line in Serial Monitor (or every row in the dashboard event log).

| Step | Duration (min) | Gunshot alerts | Chainsaw alerts | Notes |
|---|---|---|---|---|
| A1 quiet |  |  |  |  |
| A2 activity |  |  |  |  |
| A3 media |  |  |  |  |
| **Total** | **60** |  |  |  |

**False alarms per hour** = total alerts ÷ (total minutes ÷ 60).
Target for a demo: **≤ 1 per hour**. Each `[GUARD] Rejected ...` line is a false alarm the safety checks caught; it's worth noting how many there were.

---

## Test B: Detection rate vs. distance

**Goal:** how often a real threat sound is detected, and how far away it still works.

Use **5 different** gunshot clips and **5 different** chainsaw clips (not the exact ones you recorded for training). Play each clip **twice** at each distance → 10 trials per cell. Wait at least **7 seconds** between trials (the alert cooldown is 6 s).

- Gunshot = a single shot (or a short burst) counts as one trial.
- Chainsaw = play for **5 seconds** = one trial.

| Distance | Gunshot detected / 10 | Chainsaw detected / 10 | Wrong label (e.g. gun→saw) |
|---|---|---|---|
| 1 m |  |  |  |
| 3 m |  |  |  |
| 5 m |  |  |  |
| 8 m (optional) |  |  |  |

**Detection rate** = detected ÷ trials. Target for a demo: **≥ 9/10 at 1 m and ≥ 7/10 at 3 m**.

---

## Test C: Two-node confirmation & location

Place Node 1 and Node 2 about **3–5 m apart**. Play a threat sound:

| Trial | Phone position | Dashboard severity | Location shown | Correct side? |
|---|---|---|---|---|
| C1 | Next to Node 1 |  |  |  |
| C2 | Next to Node 2 |  |  |  |
| C3 | Halfway between |  |  |  |

Expected: C1 → "toward ZONE_NORTH", C2 → "toward ZONE_LAKE", C3 → "Midpoint" (or close to it).
Remember that location is **approximate** (based on loudness ratio), not exact positioning.

---

## Test D: Evidence clip & Telegram timing

For 5 alerts, record:

| Trial | Alert → Telegram message (s) | WAV chunks received (of 240) | Threat audible in clip? |
|---|---|---|---|
| D1 |  |  |  |
| D2 |  |  |  |
| D3 |  |  |  |
| D4 |  |  |  |
| D5 |  |  |  |

Expected: Telegram arrives roughly **3–5 s** after the sound (the edge records 2 s after the alert, then streams the clip). The clip should show the threat at about **1 s** in, followed by ~2 s of after-sound.

---

## Test E: Multi-hop relay (optional)

On Node 2, set `FORCE_RELAY_ONLY_TEST 1` and paste Node 1's MAC address into `RELAY_NEIGHBOR_MAC`. Repeat 5 alerts from Node 2:

| Alerts sent | Alerts on dashboard | Shown as "Relayed via N1 (Hop 1)" | WAV chunks (avg of 240) |
|---|---|---|---|
| 5 |  |  |  |

---

## Summary table (for your report)

| Metric | Before retraining | After retraining |
|---|---|---|
| False alarms per hour (Test A) |  |  |
| Gunshot detection @ 1 m / 3 m |  |  |
| Chainsaw detection @ 1 m / 3 m |  |  |
| On-mic model check (`evaluate_recordings.py`): non-threat false-alert % |  |  |
| On-mic model check: gunshot / chainsaw detection % |  |  |
| Two-node location correct (Test C) | / 3 | / 3 |
