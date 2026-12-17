/*
 * ESP32 Acoustic Guardian — Edge Acoustic Sensor Node (Node 1 / Node 2)
 * Project: Bird-Strike / Poaching (Gunshot), Illegal Logging (Chainsaw),
 *          Avian Biodiversity Monitoring, Multi-Hop ESP-NOW Mesh & WAV Evidence
 *          UN SDG 15 (Life on Land) & SDG 13 (Climate Action)
 *
 * Verified Hardware Pinout (ESP32 DevKit V1 + INMP441 I2S MEMS Microphone):
 *   VDD -> 3.3V (add 100 nF ceramic decoupling capacitor across VDD & GND)
 *   GND -> GND
 *   L/R -> GND (Left I2S channel)
 *   SD  -> GPIO 33
 *   WS  -> GPIO 25
 *   SCK -> GPIO 32
 *
 * Required Arduino Library (Arduino IDE Library Manager):
 *   - Chirale_TensorFlowLite (v2.0.0)
 */

#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_idf_version.h>
#include <driver/i2s.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "dsp_mfcc.h"
#include "model_data.h"

// Uncomment to verify C++ DSP + TFLite parity against Python (+/- 0.02) on boot:
#define RUN_SELF_TEST 1
#ifdef RUN_SELF_TEST
#include "test_vectors.h"
#endif

// ==================== NODE & MESH CONFIGURATION ====================
#define NODE_ID               1             // Set to 1 for Node 1, 2 for Node 2
#define ZONE_NAME             "ZONE_NORTH"  // "ZONE_NORTH" (Node 1) or "ZONE_LAKE" (Node 2)

// Multi-Hop Mesh Relay Controls
#define ENABLE_MESH_RELAY     1             // 1 = Relay hop_count==0 packets from neighbor nodes to Gateway
#define FORCE_RELAY_ONLY_TEST 0             // Set to 1 on Node 2 to send ONLY to Node 1's MAC for desk multi-hop demo

// Replace with your Gateway's printed MAC address, or leave 0xFF broadcast for quick pairing
uint8_t GATEWAY_MAC[6]        = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
// Set to Node 1's printed MAC address when testing FORCE_RELAY_ONLY_TEST == 1 on Node 2
uint8_t RELAY_NEIGHBOR_MAC[6] = { 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01 };

// Must match the Wi-Fi channel printed by gateway_node.ino on boot (1..13)
#define ESPNOW_WIFI_CHANNEL   1
// Optional: set your Gateway's Wi-Fi SSID here to auto-discover its channel on boot
#define GATEWAY_WIFI_SSID     ""

// ==================== VERIFIED INMP441 GPIO PINOUT ====================
#define I2S_SD   33
#define I2S_WS   25
#define I2S_SCK  32
#define I2S_PORT I2S_NUM_0

// ==================== AUDIO & DUAL-GATE PARAMETERS ====================
#define SAMPLE_RATE               GUARDIAN_SAMPLE_RATE
#define FRAME_LEN                 256                     // 16 ms DMA frame @ 16 kHz
#define RING_BUFFER_LEN           GUARDIAN_WINDOW_SAMPLES // 16,000 samples (1.0 s = 32,000 bytes)

#define IMPULSE_TAIL_WAIT_MS      250     // Target echo-tail duration (~256 ms = 16 frames @ 16 ms)
#define IMPULSE_TAIL_FRAMES       16      // Exact non-blocking I2S frame count after impulse peak
#define IMPULSE_LOCKOUT_MS        800     // Impulse re-trigger cooldown
#define SLIDING_CHECK_MS          500     // Continuous energy-gated sliding window interval
#define ALERT_CONF_THRESHOLD      0.75f   // Baseline probability threshold
#define WAV_EVIDENCE_CONF_THRESH  0.80f   // Stream 3.0s WAV evidence when confidence >= 0.80
#define ALERT_COOLDOWN_MS         6000    // Per-event-type cooldown (ms)
#define HEARTBEAT_INTERVAL_MS     30000   // 30s health heartbeat with bird_index

// 3.0-second 8 kHz 16-bit mono WAV evidence buffer (48,000 bytes = 240 x 200-byte chunks)
// TinyML still runs at full 16 kHz in ringBuffer; evidenceRing decimates 2:1 on the fly.
// The clip is CENTERED on the threat: ~1.0 s BEFORE the alert + 2.0 s AFTER the alert
// (PKT_ALERT is sent instantly; audio is streamed once the post-trigger capture finishes).
#define EVIDENCE_SAMPLE_RATE      8000
#define EVIDENCE_BUFFER_LEN       24000   // 3.0 s @ 8 kHz = 48,000 bytes (zero extra TX copy!)
#define WAV_POST_TRIGGER_SAMPLES  16000   // 2.0 s @ 8 kHz recorded AFTER the alert fires
#define WAV_TARGET_PEAK           26000   // Auto-gain WAV clip so quiet captures are clearly audible
#define WAV_MAX_GAIN              8.0f
#define WAV_TOTAL_CHUNKS          240     // 240 * 200 bytes = 48,000 bytes (3.0 s @ 8 kHz int16)
#define WAV_CHUNK_BYTES           200

// ==================== UNIFIED MULTI-HOP ESP-NOW PROTOCOL ====================
enum MsgType : uint8_t {
  PKT_HEARTBEAT   = 1,
  PKT_ALERT       = 2,
  PKT_AUDIO_CHUNK = 3
};

enum ThreatType : uint8_t {
  THREAT_NONE     = 0,
  THREAT_CHAINSAW = 1,
  THREAT_GUNSHOT  = 2
};

typedef struct __attribute__((packed)) {
  uint8_t  msg_type;              // 1 = Heartbeat, 2 = Threat Alert, 3 = 200-byte Audio Chunk
  uint8_t  origin_id;             // 1 for Node 1, 2 for Node 2
  uint8_t  sender_id;             // ID of the board transmitting this hop
  uint8_t  hop_count;             // 0 = direct from origin, 1 = relayed via neighbor node
  uint32_t event_id;              // Unique ID per alert/heartbeat for deduplication
  char     zone_name[16];         // "ZONE_NORTH" or "ZONE_LAKE"
  uint8_t  threat_type;           // 0 = none, 1 = chainsaw, 2 = gunshot
  float    confidence;            // 0.0 to 1.0
  float    rms_level;             // Current signal RMS for loudness comparison
  float    bird_index;            // 0.0 to 100.0 passive avian biodiversity score
  uint16_t chunk_index;           // 0 to 239 for 3.0s WAV streaming
  uint16_t total_chunks;          // 240 chunks = 48,000 bytes = 3.0 s @ 8 kHz int16_t
  uint8_t  audio_payload[200];    // Raw PCM slice for PKT_AUDIO_CHUNK
} GuardianPacket;

static_assert(sizeof(GuardianPacket) <= 250, "GuardianPacket exceeds ESP-NOW 250-byte payload limit");

// ==================== MESH RELAY DEDUP CACHE & QUEUE ====================
#define DEDUP_CACHE_SIZE 16

struct DedupKey {
  uint8_t  origin_id;
  uint32_t event_id;
  uint8_t  msg_type;
  uint16_t chunk_index;
  bool     valid;
};

struct RingPhysics {
  int32_t winPeak;
  float   maxBlkRms;
  float   medBlkRms;
  float   p25BlkRms;
  float   burstRatio;
  float   afterRatio;
  float   zcrPeak;
  float   zcrWin;
  float   continuity;
  int     zeroBlocks;
  int     loudBlocks;
  int     peakBlkIdx;
};

DedupKey dedupCache[DEDUP_CACHE_SIZE];
int dedupHead = 0;
portMUX_TYPE dedupMux = portMUX_INITIALIZER_UNLOCKED;
QueueHandle_t relayQueue = nullptr;

// ==================== RUNTIME BUFFERS & STATE ====================
int32_t rawBuffer[FRAME_LEN];
int16_t frameBuffer[FRAME_LEN];
int16_t* ringBuffer = nullptr;       // 32 KB heap-allocated 1.0s @ 16 kHz buffer for TinyML
int16_t* evidenceRing = nullptr;     // 48 KB heap-allocated 3.0s @ 8 kHz buffer for WAV evidence
volatile size_t ringWriteIdx = 0;
size_t ringSamplesFilled = 0;        // Ensures 1.0s of fresh live audio before any inference
size_t evidenceWriteIdx = 0;

// Post-trigger WAV capture state (keeps recording 2.0 s after the alert before streaming)
bool       wavCapturePending = false;
int32_t    wavPostSamplesLeft = 0;
uint32_t   wavPendingEventId = 0;
ThreatType wavPendingThreat = THREAT_NONE;
float      wavPendingConfidence = 0.0f;
float      wavPendingRms = 0.0f;

// Calibrated for unclipped INMP441 >> 13 shift (4x more headroom than >> 11 so close talking
// never hard-clips into false gunshots/chainsaws; quiet room ~150-300 RMS, fans up to 1500 RMS)
float bgRms = 220.0f;
float birdIndex = 20.0f;             // Passive avian biodiversity EMA (0.0 - 100.0)
unsigned long impulseLockoutUntil = 0;
unsigned long lastThreatDetectedMs = 0;
int pendingImpulseFrames = 0;        // Counts down 16 I2S frames (~256 ms) without delay()
float pendingImpulsePeak = 0.0f;
float pendingImpulseRms = 0.0f;

int chainsawConfirmStreak = 0;
int gunshotConfirmStreak = 0;
unsigned long lastAlertSentMs[3] = { 0, 0, 0 };
unsigned long lastHeartbeatMs = 0;
uint32_t eventCounter = 0;
volatile uint32_t espNowFailCount = 0;

// ==================== TFLITE MICRO GLOBALS ====================
uint8_t* tensor_arena = nullptr;
const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

DspMfccExtractor mfccExtractor;

// ==================== HELPERS ====================
const uint8_t* getPrimaryTxMac() {
#if FORCE_RELAY_ONLY_TEST
  return RELAY_NEIGHBOR_MAC;
#else
  return GATEWAY_MAC;
#endif
}

uint32_t nextEventId() {
  eventCounter++;
  // Mix NODE_ID + monotonic counter + boot-time seed so IDs stay unique across resets
  return ((uint32_t)NODE_ID << 24) ^ (eventCounter * 2654435761UL) ^ (uint32_t)(millis() & 0xFFFFUL);
}

bool isDuplicateAndRemember(uint8_t origin_id, uint32_t event_id, uint8_t msg_type, uint16_t chunk_index) {
  portENTER_CRITICAL(&dedupMux);
  for (int i = 0; i < DEDUP_CACHE_SIZE; i++) {
    if (dedupCache[i].valid &&
        dedupCache[i].origin_id == origin_id &&
        dedupCache[i].event_id == event_id &&
        dedupCache[i].msg_type == msg_type &&
        dedupCache[i].chunk_index == chunk_index) {
      portEXIT_CRITICAL(&dedupMux);
      return true;
    }
  }
  dedupCache[dedupHead] = { origin_id, event_id, msg_type, chunk_index, true };
  dedupHead = (dedupHead + 1) % DEDUP_CACHE_SIZE;
  portEXIT_CRITICAL(&dedupMux);
  return false;
}

// ==================== ESP-NOW CALLBACKS & RELAY TASK ====================
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0)
void onEspNowSent(const wifi_tx_info_t* tx_info, esp_now_send_status_t status) {
  (void)tx_info;
  if (status != ESP_NOW_SEND_SUCCESS) {
    espNowFailCount++;
  }
}
#else
void onEspNowSent(const uint8_t* mac_addr, esp_now_send_status_t status) {
  (void)mac_addr;
  if (status != ESP_NOW_SEND_SUCCESS) {
    espNowFailCount++;
  }
}
#endif

#if ENABLE_MESH_RELAY
void handleIncomingMeshPacket(const uint8_t* data, int len) {
  if (len != (int)sizeof(GuardianPacket) || relayQueue == nullptr) return;

  GuardianPacket pkt;
  memcpy(&pkt, data, sizeof(GuardianPacket));

  // Only relay packets originating from a neighbor node with hop_count == 0
  if (pkt.origin_id == 0 || pkt.origin_id == NODE_ID) return;
  if (pkt.hop_count != 0) return;
  if (pkt.msg_type < PKT_HEARTBEAT || pkt.msg_type > PKT_AUDIO_CHUNK) return;

  if (isDuplicateAndRemember(pkt.origin_id, pkt.event_id, pkt.msg_type, pkt.chunk_index)) {
    return;
  }

  pkt.hop_count = 1;
  pkt.sender_id = NODE_ID;
  xQueueSend(relayQueue, &pkt, 0);
}

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
void onEspNowRecv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  (void)info;
  handleIncomingMeshPacket(data, len);
}
#else
void onEspNowRecv(const uint8_t* mac, const uint8_t* data, int len) {
  (void)mac;
  handleIncomingMeshPacket(data, len);
}
#endif

// Dedicated Core-0 task forwards queued neighbor packets to Gateway without blocking I2S or TinyML
void meshRelayTask(void* param) {
  (void)param;
  GuardianPacket pkt;
  for (;;) {
    if (xQueueReceive(relayQueue, &pkt, portMAX_DELAY) == pdTRUE) {
      esp_err_t err = esp_now_send(GATEWAY_MAC, (const uint8_t*)&pkt, sizeof(GuardianPacket));
      if (pkt.msg_type != PKT_AUDIO_CHUNK || pkt.chunk_index == 0 || pkt.chunk_index == WAV_TOTAL_CHUNKS - 1) {
        Serial.print("[MESH RELAY] Node ");
        Serial.print(pkt.origin_id);
        Serial.print(" -> Gateway | type=");
        Serial.print(pkt.msg_type);
        if (pkt.msg_type == PKT_AUDIO_CHUNK) {
          Serial.print(" chunk=");
          Serial.print(pkt.chunk_index);
        }
        Serial.print(" | hop=1 | tx=");
        Serial.println(err == ESP_OK ? "OK" : "ERR");
      }
      // Pace relayed audio chunks cleanly so ESP-NOW TX queue never overflows
      if (pkt.msg_type == PKT_AUDIO_CHUNK) {
        vTaskDelay(pdMS_TO_TICKS(2));
      }
    }
  }
}
#endif

int32_t detectGatewayChannel(const char* ssid) {
  if (!ssid || ssid[0] == '\0') return ESPNOW_WIFI_CHANNEL;
  int n = WiFi.scanNetworks();
  for (int i = 0; i < n; i++) {
    if (WiFi.SSID(i) == ssid) {
      int32_t ch = WiFi.channel(i);
      WiFi.scanDelete();
      return ch;
    }
  }
  WiFi.scanDelete();
  return ESPNOW_WIFI_CHANNEL;
}

bool addEspNowPeer(const uint8_t* mac, uint8_t channel) {
  if (esp_now_is_peer_exist(mac)) return true;
  esp_now_peer_info_t peerInfo = {};
  memcpy(peerInfo.peer_addr, mac, 6);
  peerInfo.channel = channel;
  peerInfo.encrypt = false;
  return (esp_now_add_peer(&peerInfo) == ESP_OK);
}

bool espnow_init() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();

  int32_t channel = detectGatewayChannel(GATEWAY_WIFI_SSID);
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel((uint8_t)channel, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    Serial.println("[ERROR] esp_now_init() failed!");
    return false;
  }
  esp_now_register_send_cb(onEspNowSent);

#if ENABLE_MESH_RELAY
  memset(dedupCache, 0, sizeof(dedupCache));
  relayQueue = xQueueCreate(32, sizeof(GuardianPacket));
  if (relayQueue != nullptr) {
    esp_now_register_recv_cb(onEspNowRecv);
    xTaskCreatePinnedToCore(meshRelayTask, "MeshRelay", 3072, nullptr, 2, nullptr, 0);
  } else {
    Serial.println("[WARN] Failed to create mesh relayQueue!");
  }
#endif

  if (!addEspNowPeer(GATEWAY_MAC, (uint8_t)channel)) {
    Serial.println("[ERROR] Failed to add GATEWAY_MAC peer!");
    return false;
  }
#if FORCE_RELAY_ONLY_TEST
  if (!addEspNowPeer(RELAY_NEIGHBOR_MAC, (uint8_t)channel)) {
    Serial.println("[ERROR] Failed to add RELAY_NEIGHBOR_MAC peer!");
    return false;
  }
#endif

  Serial.print("[ESP-NOW] Node ");
  Serial.print(NODE_ID);
  Serial.print(" (");
  Serial.print(ZONE_NAME);
  Serial.print(") MAC=");
  Serial.print(WiFi.macAddress());
  Serial.print(" Ch=");
  Serial.print(channel);
  Serial.print(" PacketBytes=");
  Serial.print(sizeof(GuardianPacket));
#if FORCE_RELAY_ONLY_TEST
  Serial.print(" [FORCE_RELAY_ONLY_TEST -> Neighbor MAC]");
#endif
  Serial.println();
  return true;
}

void sendHeartbeat() {
  GuardianPacket pkt = {};
  pkt.msg_type = PKT_HEARTBEAT;
  pkt.origin_id = NODE_ID;
  pkt.sender_id = NODE_ID;
  pkt.hop_count = 0;
  pkt.event_id = nextEventId();
  strncpy(pkt.zone_name, ZONE_NAME, sizeof(pkt.zone_name) - 1);
  pkt.threat_type = THREAT_NONE;
  pkt.confidence = 1.0f;
  pkt.rms_level = bgRms;
  pkt.bird_index = birdIndex;
  pkt.chunk_index = 0;
  pkt.total_chunks = 0;

  esp_err_t err = esp_now_send(getPrimaryTxMac(), (const uint8_t*)&pkt, sizeof(GuardianPacket));
  Serial.print("[HEARTBEAT] bgRms=");
  Serial.print(bgRms, 1);
  Serial.print(" | birdIndex=");
  Serial.print(birdIndex, 1);
  Serial.print(" | tx=");
  Serial.println(err == ESP_OK ? "OK" : "ERR");
}

void sendThreatAndOptionalWav(ThreatType threat, float confidence, float rmsLevel) {
  uint32_t evtId = nextEventId();
  // Only one WAV capture at a time; a second alert during capture is still sent instantly (no clip)
  bool includeWav = (confidence >= WAV_EVIDENCE_CONF_THRESH && evidenceRing != nullptr && !wavCapturePending);

  // 1. Send PKT_ALERT immediately (zero latency for Telegram + multi-node localization)
  GuardianPacket pkt = {};
  pkt.msg_type = PKT_ALERT;
  pkt.origin_id = NODE_ID;
  pkt.sender_id = NODE_ID;
  pkt.hop_count = 0;
  pkt.event_id = evtId;
  strncpy(pkt.zone_name, ZONE_NAME, sizeof(pkt.zone_name) - 1);
  pkt.threat_type = (uint8_t)threat;
  pkt.confidence = confidence;
  pkt.rms_level = rmsLevel;
  pkt.bird_index = birdIndex;
  pkt.chunk_index = 0;
  pkt.total_chunks = includeWav ? WAV_TOTAL_CHUNKS : 0;

  esp_err_t err = esp_now_send(getPrimaryTxMac(), (const uint8_t*)&pkt, sizeof(GuardianPacket));
  Serial.print(">>> ALERT TX (event=");
  Serial.print(evtId);
  Serial.print(") ");
  Serial.print(threat == THREAT_GUNSHOT ? "GUNSHOT" : "CHAINSAW");
  Serial.print(" ");
  Serial.print(confidence * 100.0f, 1);
  Serial.print("% | tx=");
  Serial.println(err == ESP_OK ? "OK" : "ERR");

  // 2. Arm post-trigger capture: keep recording 2.0 s more, then stream the centered 3.0 s clip
  if (includeWav) {
    wavCapturePending = true;
    wavPostSamplesLeft = WAV_POST_TRIGGER_SAMPLES;
    wavPendingEventId = evtId;
    wavPendingThreat = threat;
    wavPendingConfidence = confidence;
    wavPendingRms = rmsLevel;
    Serial.println("[WAV] Recording 2.0 s post-trigger audio (clip = 1.0 s before + 2.0 s after)...");
  }
}

// Streams the 3.0 s evidence clip (1.0 s pre-trigger + 2.0 s post-trigger) as 240 ESP-NOW chunks
void streamPendingWavEvidence() {
  wavCapturePending = false;
  if (evidenceRing == nullptr) return;

  size_t wavStartIdx = evidenceWriteIdx;  // Oldest sample = exactly 3.0 s ago

  // Auto-gain: scale clip so its peak reaches ~WAV_TARGET_PEAK (max 8x) for clear playback
  int32_t clipPeak = 1;
  for (size_t i = 0; i < EVIDENCE_BUFFER_LEN; i++) {
    int32_t v = evidenceRing[i];
    if (v < 0) v = -v;
    if (v > clipPeak) clipPeak = v;
  }
  float gain = (float)WAV_TARGET_PEAK / (float)clipPeak;
  if (gain > WAV_MAX_GAIN) gain = WAV_MAX_GAIN;
  if (gain < 1.0f) gain = 1.0f;

  GuardianPacket pkt = {};
  pkt.msg_type = PKT_AUDIO_CHUNK;
  pkt.origin_id = NODE_ID;
  pkt.sender_id = NODE_ID;
  pkt.hop_count = 0;
  pkt.event_id = wavPendingEventId;
  strncpy(pkt.zone_name, ZONE_NAME, sizeof(pkt.zone_name) - 1);
  pkt.threat_type = (uint8_t)wavPendingThreat;
  pkt.confidence = wavPendingConfidence;
  pkt.rms_level = wavPendingRms;
  pkt.bird_index = birdIndex;
  pkt.total_chunks = WAV_TOTAL_CHUNKS;

  const uint8_t* destMac = getPrimaryTxMac();
  uint32_t failsBefore = espNowFailCount;
  unsigned long tStart = millis();
  int16_t chunkSamples[WAV_CHUNK_BYTES / 2];  // 100 samples = 200 bytes
  int queuedOk = 0;

  for (uint16_t c = 0; c < WAV_TOTAL_CHUNKS; c++) {
    pkt.chunk_index = c;
    for (size_t k = 0; k < 100U; k++) {
      size_t idx = (wavStartIdx + (size_t)c * 100U + k) % EVIDENCE_BUFFER_LEN;
      int32_t v = (int32_t)lroundf((float)evidenceRing[idx] * gain);
      if (v > 32767) v = 32767;
      if (v < -32768) v = -32768;
      chunkSamples[k] = (int16_t)v;
    }
    memcpy(pkt.audio_payload, chunkSamples, WAV_CHUNK_BYTES);

    esp_err_t ce = esp_now_send(destMac, (const uint8_t*)&pkt, sizeof(GuardianPacket));
    if (ce == ESP_OK) {
      queuedOk++;
    } else {
      delay(5);
      if (esp_now_send(destMac, (const uint8_t*)&pkt, sizeof(GuardianPacket)) == ESP_OK) {
        queuedOk++;
      }
    }
    delay(3);
  }

  // Drain stale DMA buffers accumulated during the ~720 ms burst WITHOUT injecting zero gaps
  // (i2s_zero_dma_buffer injects digital zeros that create an artificial step -> false gunshot!)
  for (int d = 0; d < 12; d++) {
    size_t dummyBytes = 0;
    if (i2s_read(I2S_PORT, rawBuffer, sizeof(rawBuffer), &dummyBytes, pdMS_TO_TICKS(5)) != ESP_OK ||
        dummyBytes == 0) {
      break;
    }
  }

  // Force a fresh 1.0-second refill of ringBuffer before the next inference (kills feedback loops)
  ringSamplesFilled = 0;
  pendingImpulseFrames = 0;
  gunshotConfirmStreak = 0;
  chainsawConfirmStreak = 0;
  impulseLockoutUntil = millis() + 1000UL;
  lastThreatDetectedMs = millis();

  Serial.print("[WAV TX] Streamed 3.0s clip (1s pre + 2s post, gain x");
  Serial.print(gain, 1);
  Serial.print(") ");
  Serial.print(queuedOk);
  Serial.print("/");
  Serial.print(WAV_TOTAL_CHUNKS);
  Serial.print(" chunks in ");
  Serial.print(millis() - tStart);
  Serial.print("ms (txFails=");
  Serial.print(espNowFailCount - failsBefore);
  Serial.println(")");
}

// ==================== I2S & TFLITE INIT ====================
void i2s_init() {
  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = 0,
    .dma_buf_count = 12,
    .dma_buf_len = FRAME_LEN,
    .use_apll = false
  };

  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_start(I2S_PORT);
}

bool tflite_init() {
  uint8_t* raw_arena = (uint8_t*)heap_caps_malloc(GUARDIAN_TENSOR_ARENA_SIZE + 15, MALLOC_CAP_8BIT);
  if (!raw_arena) {
    Serial.println("[ERROR] Failed to allocate tensor_arena on heap!");
    return false;
  }
  tensor_arena = (uint8_t*)(((uintptr_t)raw_arena + 15) & ~((uintptr_t)15));

  tfl_model = tflite::GetModel(g_model);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] TFLite schema version mismatch!");
    return false;
  }

  static tflite::MicroMutableOpResolver<5> resolver;
  static bool resolver_ready = false;
  if (!resolver_ready) {
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver_ready = true;
  }

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, GUARDIAN_TENSOR_ARENA_SIZE);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors() failed! Increase GUARDIAN_TENSOR_ARENA_SIZE.");
    return false;
  }

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);
  if (model_input->type != kTfLiteInt8 || model_output->type != kTfLiteInt8) {
    Serial.println("[ERROR] Expected int8 quantized input/output tensors.");
    return false;
  }

  Serial.print("[TFLite] Arena used: ");
  Serial.print(interpreter->arena_used_bytes());
  Serial.print(" / ");
  Serial.print(GUARDIAN_TENSOR_ARENA_SIZE);
  Serial.println(" bytes");
  return true;
}

// ==================== IMPULSE & SPEECH-REJECTION PHYSICS GUARD ====================
// Inspects the 62 x 16ms blocks of the 1.0s ringBuffer (< 0.3 ms) to reject:
//   - Human talking / breath plosives (low peak ZCR < 0.13, syllable pauses / low continuity)
//   - Steady room fan / AC / 50-100 Hz hum (flat burstRatio ~ 1.0-1.3)
//   - 1-12 ms EMI / breadboard clicks (loudBlocks == 1, afterRatio ~ 1.0)
//   - Loose-wire silence or digital zero gaps (zeroBlocks > 1)
RingPhysics analyzeRingPhysics(const int16_t* ring, size_t writeIdx, float currentBgRms) {
  constexpr int NUM_BLKS = 62;  // 62 * 256 = 15,872 samples (~0.992 s)
  float blkRms[NUM_BLKS];
  float sortedRms[NUM_BLKS];

  RingPhysics rp = {};
  rp.maxBlkRms = 0.0f;
  rp.peakBlkIdx = 0;

  int32_t winCrossings = 0;
  int32_t prevWinSample = ring[writeIdx % RING_BUFFER_LEN];

  for (int b = 0; b < NUM_BLKS; b++) {
    size_t base = (writeIdx + (size_t)b * 256U) % RING_BUFFER_LEN;
    double sumSq = 0.0;
    for (int i = 0; i < 256; i++) {
      int32_t v = ring[(base + (size_t)i) % RING_BUFFER_LEN];
      int32_t av = (v < 0) ? -v : v;
      if (av > rp.winPeak) rp.winPeak = av;
      if (prevWinSample * v < 0) winCrossings++;
      prevWinSample = v;
      sumSq += (double)v * (double)v;
    }
    float r = sqrtf((float)(sumSq / 256.0));
    blkRms[b] = r;
    sortedRms[b] = r;
    if (r < 5.0f) rp.zeroBlocks++;
    if (r > rp.maxBlkRms) {
      rp.maxBlkRms = r;
      rp.peakBlkIdx = b;
    }
  }
  rp.zcrWin = (float)winCrossings / (float)(NUM_BLKS * 256 - 1);

  // Insertion sort 62 floats for exact median & 25th-percentile block RMS (~15 us)
  for (int i = 1; i < NUM_BLKS; i++) {
    float key = sortedRms[i];
    int j = i - 1;
    while (j >= 0 && sortedRms[j] > key) {
      sortedRms[j + 1] = sortedRms[j];
      j--;
    }
    sortedRms[j + 1] = key;
  }
  rp.medBlkRms = sortedRms[NUM_BLKS / 2];
  rp.p25BlkRms = sortedRms[NUM_BLKS / 4];
  rp.burstRatio = rp.maxBlkRms / fmaxf(rp.medBlkRms, 1.0f);
  rp.continuity = rp.p25BlkRms / fmaxf(rp.maxBlkRms, 1.0f);

  float loudThresh = fmaxf(currentBgRms * 2.2f, fmaxf(rp.medBlkRms * 1.7f, 350.0f));
  for (int b = 0; b < NUM_BLKS; b++) {
    if (blkRms[b] > loudThresh) rp.loudBlocks++;
  }

  // Average RMS in the 4 blocks (64 ms) right after the blast peak to verify real echo/decay tail
  int afterEnd = (rp.peakBlkIdx + 5 < NUM_BLKS) ? (rp.peakBlkIdx + 5) : NUM_BLKS;
  int afterCnt = afterEnd - (rp.peakBlkIdx + 1);
  if (afterCnt > 0) {
    float afterSum = 0.0f;
    for (int b = rp.peakBlkIdx + 1; b < afterEnd; b++) {
      afterSum += blkRms[b];
    }
    rp.afterRatio = (afterSum / (float)afterCnt) / fmaxf(rp.medBlkRms, 1.0f);
  } else {
    rp.afterRatio = 0.0f;
  }

  // Zero-crossing rate of 512 samples around peak blast (broadband gunshot >= 0.13; voice/thud < 0.12)
  int pkSample = rp.peakBlkIdx * 256;
  int s0 = (pkSample >= 128) ? (pkSample - 128) : 0;
  int s1 = (s0 + 512 <= (int)RING_BUFFER_LEN) ? (s0 + 512) : (int)RING_BUFFER_LEN;
  if (s1 - s0 > 1) {
    int32_t pkCrossings = 0;
    int32_t prevPk = ring[(writeIdx + (size_t)s0) % RING_BUFFER_LEN];
    for (int s = s0 + 1; s < s1; s++) {
      int32_t v = ring[(writeIdx + (size_t)s) % RING_BUFFER_LEN];
      if (prevPk * v < 0) pkCrossings++;
      prevPk = v;
    }
    rp.zcrPeak = (float)pkCrossings / (float)(s1 - s0 - 1);
  }
  return rp;
}

void classify_ring_buffer(const char* triggerSource, float rmsLevel) {
  if (ringSamplesFilled < RING_BUFFER_LEN) return;

  RingPhysics rp = analyzeRingPhysics(ringBuffer, ringWriteIdx, bgRms);
  if (rp.zeroBlocks > 1) {
    // Reject loose-wire silence or digital zero gaps before calling TFLite
    gunshotConfirmStreak = 0;
    chainsawConfirmStreak = 0;
    return;
  }

  unsigned long t0 = millis();

  mfccExtractor.extractQuantizedFromRing(
      ringBuffer,
      ringWriteIdx,
      GUARDIAN_MFCC_MEAN,
      GUARDIAN_MFCC_STD,
      model_input->params.scale,
      model_input->params.zero_point,
      model_input->data.int8);

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ERROR] TFLite Invoke() failed!");
    return;
  }

  float probs[GUARDIAN_NUM_CLASSES];
  int bestIdx = 0;
  float bestProb = -1.0f;
  for (int i = 0; i < GUARDIAN_NUM_CLASSES; i++) {
    int8_t q = model_output->data.int8[i];
    probs[i] = ((float)q - (float)model_output->params.zero_point) * model_output->params.scale;
    if (probs[i] > bestProb) {
      bestProb = probs[i];
      bestIdx = i;
    }
  }

  unsigned long elapsed = millis() - t0;
  const char* bestClass = GUARDIAN_CLASSES[bestIdx];

  Serial.print("[ML ");
  Serial.print(triggerSource);
  Serial.print(" | ");
  Serial.print(elapsed);
  Serial.print("ms] Top=");
  Serial.print(bestClass);
  Serial.print(" (");
  Serial.print(bestProb * 100.0f, 1);
  Serial.print("%) | ");
  for (int i = 0; i < GUARDIAN_NUM_CLASSES; i++) {
    Serial.print(GUARDIAN_CLASSES[i]);
    Serial.print("=");
    Serial.print(probs[i] * 100.0f, 1);
    Serial.print("% ");
  }
  Serial.print("| Bird=");
  Serial.println(birdIndex, 1);

  unsigned long now = millis();
  bool isImpulse = (strcmp(triggerSource, "IMPULSE") == 0);

  if (strcmp(bestClass, "gunshot") == 0 && bestProb >= 0.80f) {
    chainsawConfirmStreak = 0;

    // Physical impulse + broadband ZCR guard:
    //  - Rejects talking / voice plosives / breath puffs (zcrPeak ~ 0.02-0.11)
    //  - Rejects steady fan / AC / 50-100 Hz hum (burstRatio ~ 1.0-1.3)
    //  - Rejects 1-12 ms EMI pops & taps (loudBlocks == 1, afterRatio ~ 1.0)
    //  - Passes real & speaker gunshots (zcrPeak 0.15-0.45, loudBlocks 9-26, afterRatio 2-29x)
    bool passZcr = (rp.zcrPeak >= 0.12f) ||
                   (rp.zcrPeak >= 0.09f && rp.burstRatio >= 5.0f && rp.afterRatio >= 3.0f);
    bool passPhysics = (rp.winPeak >= (int32_t)fmaxf(2400.0f, bgRms * 6.0f)) &&
                       (rp.maxBlkRms >= fmaxf(800.0f, bgRms * 3.0f)) &&
                       (rp.burstRatio >= (isImpulse ? 1.8f : 2.4f)) &&
                       (rp.loudBlocks >= 3) &&
                       (rp.afterRatio >= 1.50f) &&
                       passZcr;

    if (!passPhysics) {
      Serial.print("  [GUARD] Rejected non-gunshot (pk=");
      Serial.print(rp.winPeak);
      Serial.print(" br=");
      Serial.print(rp.burstRatio, 2);
      Serial.print(" loud=");
      Serial.print(rp.loudBlocks);
      Serial.print(" tail=");
      Serial.print(rp.afterRatio, 2);
      Serial.print(" zcrPk=");
      Serial.print(rp.zcrPeak, 2);
      Serial.println(")");
      gunshotConfirmStreak = 0;
      return;
    }

    if (isImpulse && bestProb >= 0.90f && rp.burstRatio >= 2.8f &&
        (rp.zcrPeak >= 0.13f || rp.burstRatio >= 6.0f)) {
      gunshotConfirmStreak = 2;
    } else {
      gunshotConfirmStreak++;
    }

    if (gunshotConfirmStreak >= 2 && (now - lastAlertSentMs[THREAT_GUNSHOT] >= ALERT_COOLDOWN_MS)) {
      lastAlertSentMs[THREAT_GUNSHOT] = now;
      lastThreatDetectedMs = now;
      gunshotConfirmStreak = 0;
      sendThreatAndOptionalWav(THREAT_GUNSHOT, bestProb, fmaxf(rmsLevel, rp.maxBlkRms));
    }
  } else if (strcmp(bestClass, "chainsaw") == 0 && bestProb >= 0.78f) {
    gunshotConfirmStreak = 0;

    // Physical sustained-buzz guard (rejects talking / brief speech syllables):
    // Always requires 2 consecutive windows (>= 1.0s) — never single-shot bypass!
    bool passSaw = (rp.zcrWin >= 0.11f) &&
                   (rp.continuity >= 0.12f) &&
                   (rp.maxBlkRms >= fmaxf(600.0f, bgRms * 2.2f));
    if (!passSaw) {
      Serial.print("  [GUARD] Rejected non-chainsaw speech/noise (zcrW=");
      Serial.print(rp.zcrWin, 2);
      Serial.print(" cont=");
      Serial.print(rp.continuity, 2);
      Serial.print(" maxB=");
      Serial.print(rp.maxBlkRms, 0);
      Serial.println(")");
      chainsawConfirmStreak = 0;
      return;
    }

    chainsawConfirmStreak++;
    if (chainsawConfirmStreak >= 2 && (now - lastAlertSentMs[THREAT_CHAINSAW] >= ALERT_COOLDOWN_MS)) {
      lastAlertSentMs[THREAT_CHAINSAW] = now;
      lastThreatDetectedMs = now;
      chainsawConfirmStreak = 0;
      sendThreatAndOptionalWav(THREAT_CHAINSAW, bestProb, rmsLevel);
    }
  } else {
    gunshotConfirmStreak = 0;
    chainsawConfirmStreak = 0;
  }
}

#ifdef RUN_SELF_TEST
void run_self_test() {
  Serial.println("\n=== Running Boot DSP + TFLite Parity Self-Test (+/- 0.02) ===");
  int passed = 0;
  for (int s = 0; s < GUARDIAN_NUM_TEST_VECTORS; s++) {
    mfccExtractor.extractQuantizedFromRing(
        GUARDIAN_TEST_AUDIO[s],
        0,
        GUARDIAN_MFCC_MEAN,
        GUARDIAN_MFCC_STD,
        model_input->params.scale,
        model_input->params.zero_point,
        model_input->data.int8);

    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("  [FAIL] Invoke failed!");
      continue;
    }

    int bestIdx = 0;
    float bestProb = -1.0f;
    float maxAbsDiff = 0.0f;
    for (int i = 0; i < GUARDIAN_NUM_CLASSES; i++) {
      int8_t q = model_output->data.int8[i];
      float p = ((float)q - (float)model_output->params.zero_point) * model_output->params.scale;
      float diff = fabsf(p - GUARDIAN_TEST_EXPECTED_PROBS[s][i]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = i;
      }
    }

    bool ok = (maxAbsDiff <= 0.02f);
    if (ok) passed++;
    Serial.print("  Vector ");
    Serial.print(s);
    Serial.print(" [");
    Serial.print(ok ? "PASS" : "FAIL");
    Serial.print("] True=");
    Serial.print(GUARDIAN_CLASSES[GUARDIAN_TEST_LABELS[s]]);
    Serial.print(" Pred=");
    Serial.print(GUARDIAN_CLASSES[bestIdx]);
    Serial.print(" (");
    Serial.print(bestProb * 100.0f, 1);
    Serial.print("%) maxDiff=");
    Serial.println(maxAbsDiff, 4);
  }
  Serial.print("=== Self-Test Result: ");
  Serial.print(passed);
  Serial.print("/");
  Serial.print(GUARDIAN_NUM_TEST_VECTORS);
  Serial.println(" PASSED ===\n");
}
#endif

// ==================== SETUP & MAIN LOOP ====================
void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.println("\n================================================");
  Serial.print("ESP32 Acoustic Guardian — Edge Node ");
  Serial.print(NODE_ID);
  Serial.print(" (");
  Serial.print(ZONE_NAME);
  Serial.println(")");
  Serial.print("[BOOT] Free heap before alloc: ");
  Serial.println(ESP.getFreeHeap());
  Serial.flush();

  ringBuffer = (int16_t*)heap_caps_malloc(RING_BUFFER_LEN * sizeof(int16_t), MALLOC_CAP_8BIT);
  if (!ringBuffer) {
    Serial.println("[ERROR] Failed to allocate 32 KB ringBuffer on heap!");
    while (true) delay(1000);
  }
  memset(ringBuffer, 0, RING_BUFFER_LEN * sizeof(int16_t));

  evidenceRing = (int16_t*)heap_caps_malloc(EVIDENCE_BUFFER_LEN * sizeof(int16_t), MALLOC_CAP_8BIT);
  if (!evidenceRing) {
    Serial.println("[WARN] Failed to allocate 48 KB 3s evidenceRing (alerts still active, WAV disabled).");
  } else {
    memset(evidenceRing, 0, EVIDENCE_BUFFER_LEN * sizeof(int16_t));
    Serial.println("[WAV] Allocated 48 KB rolling 3.0s @ 8 kHz evidence buffer.");
  }

  mfccExtractor.begin();
  if (!tflite_init()) {
    while (true) delay(1000);
  }

#ifdef RUN_SELF_TEST
  run_self_test();
#endif

  espnow_init();
  i2s_init();

  Serial.print("[BOOT] Free heap ready: ");
  Serial.println(ESP.getFreeHeap());

  sendHeartbeat();
  lastHeartbeatMs = millis();

  Serial.println("[READY] Listening (TinyML + Bird Index + Mesh Relay + WAV Evidence)...");
}

void loop() {
  size_t bytesIn = 0;
  esp_err_t res = i2s_read(I2S_PORT, rawBuffer, sizeof(rawBuffer), &bytesIn, portMAX_DELAY);
  if (res != ESP_OK || bytesIn == 0) return;

  int samples = bytesIn / sizeof(int32_t);

  // 1. Extract 24-bit INMP441 data from 32-bit I2S frame using unclipped >> 13 shift + DC removal
  //    (>> 13 provides 4x more headroom than >> 11 so close-range talking never clips into false alerts!)
  int64_t sum = 0;
  for (int i = 0; i < samples; i++) {
    rawBuffer[i] >>= 13;
    sum += rawBuffer[i];
  }
  int32_t mean = (int32_t)(sum / samples);

  // 2. Subtract DC bias, clamp to int16_t, push to 16 kHz ringBuffer + 8 kHz 3s evidenceRing
  double sumSq = 0.0;
  int32_t framePeak = 0;
  for (int i = 0; i < samples; i++) {
    int32_t clean = rawBuffer[i] - mean;
    if (clean > 32767) clean = 32767;
    if (clean < -32768) clean = -32768;

    frameBuffer[i] = (int16_t)clean;
    ringBuffer[ringWriteIdx] = (int16_t)clean;
    ringWriteIdx = (ringWriteIdx + 1) % RING_BUFFER_LEN;

    int32_t absVal = abs(clean);
    if (absVal > framePeak) framePeak = absVal;
    sumSq += (double)clean * (double)clean;
  }

  // Downsample 2:1 (16 kHz -> 8 kHz) into rolling 3.0-second WAV evidence buffer
  int evidenceWritten = 0;
  if (evidenceRing != nullptr) {
    for (int i = 0; i + 1 < samples; i += 2) {
      int32_t avg = ((int32_t)frameBuffer[i] + (int32_t)frameBuffer[i + 1]) >> 1;
      evidenceRing[evidenceWriteIdx] = (int16_t)avg;
      evidenceWriteIdx = (evidenceWriteIdx + 1) % EVIDENCE_BUFFER_LEN;
      evidenceWritten++;
    }
  }

  // Post-trigger WAV capture: once 2.0 s of after-alert audio is recorded, stream the centered clip
  if (wavCapturePending) {
    wavPostSamplesLeft -= evidenceWritten;
    if (wavPostSamplesLeft <= 0 || evidenceRing == nullptr) {
      streamPendingWavEvidence();
      return;  // ringBuffer refills fresh after streaming
    }
  }

  if (ringSamplesFilled < RING_BUFFER_LEN) {
    ringSamplesFilled += (size_t)samples;
    if (ringSamplesFilled > RING_BUFFER_LEN) ringSamplesFilled = RING_BUFFER_LEN;
  }

  float frameRms = sqrtf((float)(sumSq / samples));
  float crestFactor = (frameRms > 1.0f) ? ((float)framePeak / frameRms) : 0.0f;
  unsigned long now = millis();

  // Feature 1: Passive Avian Biodiversity EMA (2-8 kHz ratio) during non-threat listening
  static uint8_t birdFrameDiv = 0;
  if (samples == FRAME_LEN &&
      pendingImpulseFrames == 0 &&
      now > impulseLockoutUntil &&
      (now - lastThreatDetectedMs > 3000UL) &&
      (++birdFrameDiv >= 4)) {  // Every 4th frame (~64 ms) -> < 0.6% CPU
    birdFrameDiv = 0;
    float frameScore = mfccExtractor.computeBirdBandRatio(frameBuffer);
    birdIndex = 0.95f * birdIndex + 0.05f * frameScore;
  }

  // Warm-up / post-TX refill: smoothly calibrate bgRms until 1 full second of live audio is buffered
  if (ringSamplesFilled < RING_BUFFER_LEN) {
    if (frameRms > 8.0f && frameRms < 1500.0f && crestFactor < 3.5f) {
      bgRms = 0.85f * bgRms + 0.15f * frameRms;
      if (bgRms < 60.0f) bgRms = 60.0f;
      if (bgRms > 1500.0f) bgRms = 1500.0f;
    }
    if (now - lastHeartbeatMs >= HEARTBEAT_INTERVAL_MS) {
      lastHeartbeatMs = now;
      sendHeartbeat();
    }
    return;
  }

  // Accumulate 500 ms RMS & peak for continuous energy-gated sliding window
  static double winSumSq = 0.0;
  static uint32_t winSamples = 0;
  static int32_t winPeak = 0;
  winSumSq += sumSq;
  winSamples += samples;
  if (framePeak > winPeak) winPeak = framePeak;

  // 3. Path A — Fast Impulse Trigger (16 non-blocking DMA frames = ~256 ms tail, calibrated for >> 13)
  if (pendingImpulseFrames > 0) {
    pendingImpulseFrames--;
    if (pendingImpulseFrames == 0) {
      Serial.print("[PATH A: IMPULSE] Peak=");
      Serial.print((int)pendingImpulsePeak);
      Serial.print(" | RMS=");
      Serial.print(pendingImpulseRms, 1);
      Serial.print(" | bgRms=");
      Serial.println(bgRms, 1);
      classify_ring_buffer("IMPULSE", pendingImpulseRms);
    }
  } else if (now > impulseLockoutUntil &&
             framePeak > fmaxf(2400.0f, bgRms * 6.5f) &&
             frameRms > fmaxf(800.0f, bgRms * 3.2f) &&
             crestFactor > 2.6f) {
    pendingImpulseFrames = IMPULSE_TAIL_FRAMES;
    pendingImpulsePeak = (float)framePeak;
    pendingImpulseRms = frameRms;
    impulseLockoutUntil = now + IMPULSE_LOCKOUT_MS;
  } else if (now > impulseLockoutUntil && frameRms > 8.0f && frameRms < 1500.0f && crestFactor < 3.5f) {
    // Adaptive steady-room noise floor (tracks fans/AC cleanly without tracking impulses or chainsaws)
    float alpha = (frameRms < bgRms) ? 0.05f : 0.004f;
    bgRms = (1.0f - alpha) * bgRms + alpha * frameRms;
    if (bgRms < 60.0f) bgRms = 60.0f;
    if (bgRms > 1500.0f) bgRms = 1500.0f;
  }

  // 4. Path B — Continuous 500 ms Energy-Gated Sliding Window (calibrated for >> 13 gain)
  static unsigned long lastSlidingCheck = 0;
  if (now - lastSlidingCheck >= SLIDING_CHECK_MS) {
    lastSlidingCheck = now;
    float halfSecRms = (winSamples > 0) ? sqrtf((float)(winSumSq / winSamples)) : 0.0f;
    int32_t halfSecPeak = winPeak;
    winSumSq = 0.0;
    winSamples = 0;
    winPeak = 0;

    float rmsThresh = fmaxf(600.0f, bgRms * 2.4f);
    float peakThresh = fmaxf(2400.0f, bgRms * 6.5f);
    if (pendingImpulseFrames == 0 && (halfSecRms > rmsThresh || halfSecPeak > peakThresh)) {
      Serial.print("[PATH B: WINDOW] 0.5s_RMS=");
      Serial.print(halfSecRms, 1);
      Serial.print(" | Peak=");
      Serial.print(halfSecPeak);
      Serial.print(" | bgRms=");
      Serial.println(bgRms, 1);
      classify_ring_buffer("WINDOW", halfSecRms);
    } else if (halfSecRms <= rmsThresh && halfSecPeak <= peakThresh) {
      chainsawConfirmStreak = 0;
      gunshotConfirmStreak = 0;
    }
  }

  // 5. 30-second health heartbeat with passive avian biodiversity score
  if (now - lastHeartbeatMs >= HEARTBEAT_INTERVAL_MS) {
    lastHeartbeatMs = now;
    sendHeartbeat();
  }
}
