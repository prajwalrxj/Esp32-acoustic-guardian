/*
 * ESP32 Acoustic Guardian — Central Gateway Node (Node 3)
 * Receives unified multi-hop ESP-NOW GuardianPackets from Edge Nodes 1 & 2:
 *   1. Tracks passive Avian Biodiversity Score (0-100) per zone
 *   2. Displays Direct (Hop 0) vs. Multi-Hop Relayed (Hop 1) mesh routing
 *   3. Performs 2-Node Acoustic Threat Localization (Δt + RMS ratio) within 5s window
 *   4. Reassembles 3-second 8 kHz WAV evidence (240 x 200B chunks) into a single
 *      48,000-byte RAM buffer and serves GET /latest_alert.wav + HTML5 audio player
 *   5. Defers Telegram Bot HTTPS alerts until WAV streaming completes (or 1200 ms)
 *      so TLS never blocks incoming ESP-NOW audio chunks
 *
 * Verified Hardware Pinout (ESP32 DevKit V1):
 *   Onboard Alert LED -> GPIO 2
 *   Active Buzzer     -> GPIO 26 (optional; toggle ENABLE_BUZZER below)
 *   0.96" SSD1306 I2C -> SDA = GPIO 21, SCL = GPIO 22 (optional; toggle ENABLE_OLED below)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_idf_version.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ==================== USER CONFIGURATION ====================
const char* WIFI_SSID          = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD      = "YOUR_WIFI_PASSWORD";

// Create a bot via @BotFather and get your chat ID via @userinfobot
const char* TELEGRAM_BOT_TOKEN = "";  // e.g. "123456789:ABCdefGHI..."
const char* TELEGRAM_CHAT_ID   = "";  // e.g. "987654321"

// Fallback AP if local Wi-Fi router is unavailable in the field (http://192.168.4.1)
const char* FALLBACK_AP_SSID   = "AcousticGuardian-GW";
const char* FALLBACK_AP_PASS   = "guardian123";

// ==================== HARDWARE PINS & OPTIONS ====================
#define LED_PIN                2
#define BUZZER_PIN             26
#define ENABLE_BUZZER          1

// Uncomment if you have Adafruit_SSD1306 & Adafruit_GFX installed and wired to SDA=21, SCL=22:
// #define ENABLE_OLED 1
#ifdef ENABLE_OLED
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#define OLED_SDA 21
#define OLED_SCL 22
Adafruit_SSD1306 display(128, 64, &Wire, -1);
#endif

// ==================== PROTOCOL & NETWORK PARAMETERS ====================
#define MAX_NODES                 4
#define NODE_OFFLINE_TIMEOUT_MS   90000UL   // 90 seconds
#define CORRELATION_WINDOW_MS     5000UL    // 5-second multi-node confirmation & localization window
#define TELEGRAM_DEFER_MS         4000UL    // Edge records 2.0s post-trigger + ~0.8s streaming -> wait up to 4s for 240 WAV chunks
#define AUDIO_STREAM_LOCK_MS      1600UL    // Lock active 3s stream so simultaneous 2-node alerts don't collide
#define MAX_EVENT_LOG             30
#define GW_DEDUP_SIZE             24

#define WAV_SAMPLE_RATE           8000
#define WAV_TOTAL_CHUNKS          240
#define WAV_CHUNK_BYTES           200
#define WAV_PCM_BYTES             48000     // 240 * 200 = 48,000 bytes = 3.0 s @ 8 kHz int16_t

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

// Shared packed ESP-NOW packet (identical to firmware/edge_node/edge_node.ino)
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

struct QueuedPacket {
  GuardianPacket pkt;
  int      rssi;
  uint32_t rxMs;
};

struct NodeStatus {
  bool     seen;
  uint8_t  node_id;
  char     zone_name[16];
  float    bg_rms;
  float    latest_bird_index;
  uint8_t  last_hop_count;
  uint8_t  last_sender_id;
  uint32_t last_seen_ms;
  int      rssi;
  // Localization tracking
  uint32_t last_alert_ms;
  uint8_t  last_alert_type;
  float    last_alert_rms;
};

struct EventRecord {
  uint32_t event_id;
  uint32_t timestamp_ms;
  uint8_t  origin_id;
  uint8_t  sender_id;
  uint8_t  hop_count;
  char     zone_name[16];
  uint8_t  threat_type;
  float    confidence;
  float    rms_level;
  float    bird_index;
  bool     multi_node_critical;
  bool     expects_wav;
  char     location_str[88];
  float    location_pct_lake;     // 0.0 = ZONE_NORTH .. 100.0 = ZONE_LAKE
  long     dt_ms;
};

struct GwDedupKey {
  uint8_t  origin_id;
  uint32_t event_id;
  uint8_t  msg_type;
  bool     valid;
};

// ==================== GLOBALS ====================
QueueHandle_t rxQueue = nullptr;
WebServer server(80);
portMUX_TYPE audioMux = portMUX_INITIALIZER_UNLOCKED;

NodeStatus nodes[MAX_NODES + 1];  // Indexed by origin_id (1..MAX_NODES)
EventRecord eventLog[MAX_EVENT_LOG];
int eventLogHead = 0;
int eventLogCount = 0;

GwDedupKey gwDedup[GW_DEDUP_SIZE];
int gwDedupHead = 0;

// Single reusable 48,000-byte RAM buffer for latest 3-second threat WAV evidence
uint8_t* latestAudioPcm = nullptr;
uint8_t  audioChunkBitmap[30];    // 240 bits (30 * 8) to track unique chunks received
volatile uint32_t audioEventId = 0;
volatile uint32_t audioStreamStartMs = 0;
volatile uint16_t audioChunksReceived = 0;
volatile bool     audioHasData = false;
volatile uint8_t  audioOriginId = 0;
volatile uint8_t  audioThreatType = THREAT_NONE;
volatile float    audioConfidence = 0.0f;
char     audioZoneName[16] = "NONE";

// Deferred Telegram alert state (avoids HTTPS blocking ESP-NOW WAV chunks)
bool        pendingTelegramAlert = false;
uint32_t    pendingTelegramSinceMs = 0;
uint32_t    pendingTelegramFirstMs = 0;   // When the current pending batch began (for WAV freshness)
EventRecord pendingTelegramRecord = {};

unsigned long alertIndicatorUntil = 0;
bool criticalActive = false;
bool wifiConnected = false;

const char* threatTypeName(uint8_t threat) {
  switch (threat) {
    case THREAT_CHAINSAW: return "CHAINSAW";
    case THREAT_GUNSHOT:  return "GUNSHOT";
    default:              return "NONE";
  }
}

String jsonEscape(const char* s) {
  String out;
  for (; s && *s; s++) {
    if (*s == '"' || *s == '\\') out += '\\';
    out += *s;
  }
  return out;
}

bool isGatewayDuplicate(uint8_t origin_id, uint32_t event_id, uint8_t msg_type) {
  for (int i = 0; i < GW_DEDUP_SIZE; i++) {
    if (gwDedup[i].valid &&
        gwDedup[i].origin_id == origin_id &&
        gwDedup[i].event_id == event_id &&
        gwDedup[i].msg_type == msg_type) {
      return true;
    }
  }
  gwDedup[gwDedupHead] = { origin_id, event_id, msg_type, true };
  gwDedupHead = (gwDedupHead + 1) % GW_DEDUP_SIZE;
  return false;
}

// ==================== ESP-NOW RECEIVE CALLBACK ====================
// Ultra-fast & non-blocking:
//   - PKT_AUDIO_CHUNK copies 200 bytes directly into latestAudioPcm (~2 us, zero queue drops!)
//   - PKT_HEARTBEAT & PKT_ALERT enqueue to FreeRTOS rxQueue for processing in loop()
void handleIncomingPacket(const uint8_t* data, int len, int rssi) {
  if (len != (int)sizeof(GuardianPacket)) return;

  const GuardianPacket* p = (const GuardianPacket*)data;
  if (p->origin_id == 0 || p->origin_id > MAX_NODES) return;

  if (p->msg_type == PKT_AUDIO_CHUNK) {
    if (!latestAudioPcm || p->chunk_index >= WAV_TOTAL_CHUNKS) return;

    uint32_t nowMs = millis();
    portENTER_CRITICAL(&audioMux);
    if (p->event_id != audioEventId) {
      // Lock onto an active or just-completed 3s capture so simultaneous 2-node
      // alerts never ping-pong and wipe each other's 48 KB buffer mid-stream.
      bool streamLocked = (audioEventId != 0) && ((nowMs - audioStreamStartMs) < AUDIO_STREAM_LOCK_MS);
      if (streamLocked || p->chunk_index >= 24) {
        portEXIT_CRITICAL(&audioMux);
        return;
      }
      audioEventId = p->event_id;
      audioStreamStartMs = nowMs;
      audioChunksReceived = 0;
      memset(audioChunkBitmap, 0, sizeof(audioChunkBitmap));
      memset(latestAudioPcm, 0, WAV_PCM_BYTES);
      audioOriginId = p->origin_id;
      audioThreatType = p->threat_type;
      audioConfidence = p->confidence;
      strncpy(audioZoneName, p->zone_name, sizeof(audioZoneName) - 1);
      audioZoneName[sizeof(audioZoneName) - 1] = '\0';
    }

    uint16_t idx = p->chunk_index;
    uint8_t byteIdx = idx >> 3;
    uint8_t bitMask = (uint8_t)(1U << (idx & 7));
    if ((audioChunkBitmap[byteIdx] & bitMask) == 0) {
      memcpy(latestAudioPcm + ((size_t)idx * WAV_CHUNK_BYTES), p->audio_payload, WAV_CHUNK_BYTES);
      audioChunkBitmap[byteIdx] |= bitMask;
      audioChunksReceived++;
      audioHasData = true;
    }
    portEXIT_CRITICAL(&audioMux);
    return;
  }

  if ((p->msg_type == PKT_HEARTBEAT || p->msg_type == PKT_ALERT) && rxQueue != nullptr) {
    QueuedPacket qp = {};
    memcpy(&qp.pkt, p, sizeof(GuardianPacket));
    qp.rssi = rssi;
    qp.rxMs = millis();
    xQueueSend(rxQueue, &qp, 0);
  }
}

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
void onEspNowRecv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  int rssi = (info && info->rx_ctrl) ? info->rx_ctrl->rssi : 0;
  handleIncomingPacket(data, len, rssi);
}
#else
void onEspNowRecv(const uint8_t* mac, const uint8_t* data, int len) {
  (void)mac;
  handleIncomingPacket(data, len, 0);
}
#endif

// ==================== OLED & TELEGRAM HELPERS ====================
void updateOled(const char* line1, const char* line2, const char* line3) {
#ifdef ENABLE_OLED
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("ACOUSTIC GUARDIAN GW");
  display.drawLine(0, 10, 127, 10, SSD1306_WHITE);
  display.setCursor(0, 16);
  display.println(line1);
  display.setCursor(0, 32);
  display.println(line2);
  display.setCursor(0, 48);
  display.println(line3);
  display.display();
#else
  (void)line1; (void)line2; (void)line3;
#endif
}

String urlEncode(const String& s) {
  String out;
  const char* hex = "0123456789ABCDEF";
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += c;
    } else if (c == ' ') {
      out += "%20";
    } else {
      uint8_t uc = (uint8_t)c;
      out += '%';
      out += hex[(uc >> 4) & 0x0F];
      out += hex[uc & 0x0F];
    }
  }
  return out;
}

void sendTelegramAlert(const EventRecord& ev) {
  if (!wifiConnected) return;
  if (TELEGRAM_BOT_TOKEN[0] == '\0' || TELEGRAM_CHAT_ID[0] == '\0') return;

  String severity = ev.multi_node_critical
                      ? "CONFIRMED MULTI-NODE CRITICAL"
                      : "SINGLE ZONE ALERT";
  String hopStr = (ev.hop_count == 0)
                    ? "Direct (Hop 0)"
                    : ("Relayed via Node " + String(ev.sender_id) + " (Hop 1)");

  String msg = "🚨 [" + severity + "]\n";
  msg += "Threat: " + String(threatTypeName(ev.threat_type)) + "\n";
  msg += "Origin: Node #" + String(ev.origin_id) + " (" + String(ev.zone_name) + ")\n";
  msg += "Route: " + hopStr + "\n";
  msg += "Confidence: " + String(ev.confidence * 100.0f, 1) + "%\n";
  msg += "Audio RMS: " + String(ev.rms_level, 1) + "\n";
  msg += "Avian Score: " + String(ev.bird_index, 1) + "/100";
  if (ev.multi_node_critical && ev.location_str[0] != '\0') {
    msg += "\nLocation: " + String(ev.location_str);
  }
  if (audioHasData && (audioEventId == ev.event_id || (millis() - audioStreamStartMs) < 5000UL)) {
    msg += "\nEvidence WAV (3s): " + String(audioChunksReceived) + "/" + String(WAV_TOTAL_CHUNKS) + " chunks ready on Gateway";
  }

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient http;
  String url = "https://api.telegram.org/bot" + String(TELEGRAM_BOT_TOKEN) +
               "/sendMessage?chat_id=" + String(TELEGRAM_CHAT_ID) +
               "&text=" + urlEncode(msg);

  http.setTimeout(6000);
  if (http.begin(client, url)) {
    int code = http.GET();
    Serial.print("[TELEGRAM] HTTP ");
    Serial.println(code);
    http.end();
  } else {
    Serial.println("[TELEGRAM] Connection failed");
  }
}

// ==================== FEATURE 3: 2-NODE ACOUSTIC LOCALIZATION ====================
void computeTwoNodeLocalization(
    const NodeStatus& n1,
    const NodeStatus& n2,
    char* outBuf,
    size_t outSize,
    float* outPctLake,
    long* outDtMs) {
  long dt_ms = (long)((int32_t)(n1.last_alert_ms - n2.last_alert_ms));
  long abs_dt = labs(dt_ms);
  float denom = n1.last_alert_rms + n2.last_alert_rms;
  float ratio_n1 = (denom > 1.0f) ? (n1.last_alert_rms / denom) : 0.5f;  // Node 1 loudness share
  float ratio_n2 = 1.0f - ratio_n1;                                      // Node 2 loudness share

  const char* z1 = n1.zone_name[0] ? n1.zone_name : "ZONE_NORTH";
  const char* z2 = n2.zone_name[0] ? n2.zone_name : "ZONE_LAKE";

  if (outDtMs) *outDtMs = dt_ms;
  if (outPctLake) *outPctLake = ratio_n2 * 100.0f;

  if (ratio_n1 >= 0.43f && ratio_n1 <= 0.57f) {
    snprintf(outBuf, outSize, "Midpoint between %s and %s (dt = %ld ms)", z1, z2, abs_dt);
  } else if (ratio_n1 > 0.57f) {
    int pct = (int)roundf(ratio_n1 * 100.0f);
    snprintf(outBuf, outSize, "~%d%% toward %s (dt = %ld ms)", pct, z1, abs_dt);
  } else {
    int pct = (int)roundf(ratio_n2 * 100.0f);
    snprintf(outBuf, outSize, "~%d%% toward %s (dt = %ld ms)", pct, z2, abs_dt);
  }
}

// ==================== PACKET PROCESSING & CORRELATION ====================
void processQueuedPacket(const QueuedPacket& qp) {
  const GuardianPacket& p = qp.pkt;
  if (p.origin_id == 0 || p.origin_id > MAX_NODES) return;

  // Deduplicate direct + relayed mesh copies of the same event
  if (isGatewayDuplicate(p.origin_id, p.event_id, p.msg_type)) {
    return;
  }

  NodeStatus& ns = nodes[p.origin_id];
  ns.seen = true;
  ns.node_id = p.origin_id;
  strncpy(ns.zone_name, p.zone_name, sizeof(ns.zone_name) - 1);
  ns.zone_name[sizeof(ns.zone_name) - 1] = '\0';
  ns.latest_bird_index = p.bird_index;
  ns.last_hop_count = p.hop_count;
  ns.last_sender_id = p.sender_id;
  ns.last_seen_ms = qp.rxMs;
  ns.rssi = qp.rssi;

  if (p.msg_type == PKT_HEARTBEAT) {
    ns.bg_rms = p.rms_level;
    Serial.print("[HEARTBEAT] Node ");
    Serial.print(p.origin_id);
    Serial.print(" (");
    Serial.print(ns.zone_name);
    Serial.print(") | ");
    Serial.print(p.hop_count == 0 ? "Direct(Hop0)" : "Relayed(Hop1)");
    Serial.print(" | bgRms=");
    Serial.print(p.rms_level, 1);
    Serial.print(" | birdIndex=");
    Serial.println(p.bird_index, 1);
    return;
  }

  if (p.msg_type != PKT_ALERT) return;

  // Update node alert metadata
  ns.last_alert_ms = qp.rxMs;
  ns.last_alert_type = p.threat_type;
  ns.last_alert_rms = p.rms_level;

  // NOTE: The WAV buffer is NOT wiped here. Edge nodes now record 2.0 s of post-trigger audio
  // before streaming, so the previous clip stays playable until the first new chunk arrives
  // (the chunk receiver in handleIncomingPacket() claims & resets the buffer atomically).

  // Feature 3: Check 2-node cross-verification & localization within 5,000 ms
  bool multiNodeConfirmed = false;
  char locStr[88] = "";
  float locPctLake = (p.origin_id == 1) ? 0.0f : 100.0f;
  long dtMs = 0;

  if ((p.threat_type == THREAT_CHAINSAW || p.threat_type == THREAT_GUNSHOT) &&
      nodes[1].seen && nodes[2].seen &&
      nodes[1].last_alert_type == p.threat_type &&
      nodes[2].last_alert_type == p.threat_type &&
      nodes[1].last_alert_ms > 0 && nodes[2].last_alert_ms > 0) {
    long diff = labs((long)nodes[1].last_alert_ms - (long)nodes[2].last_alert_ms);
    if ((uint32_t)diff <= CORRELATION_WINDOW_MS) {
      multiNodeConfirmed = true;
      computeTwoNodeLocalization(nodes[1], nodes[2], locStr, sizeof(locStr), &locPctLake, &dtMs);
    }
  }

  EventRecord rec = {};
  rec.event_id = p.event_id;
  rec.timestamp_ms = qp.rxMs;
  rec.origin_id = p.origin_id;
  rec.sender_id = p.sender_id;
  rec.hop_count = p.hop_count;
  strncpy(rec.zone_name, ns.zone_name, sizeof(rec.zone_name) - 1);
  rec.threat_type = p.threat_type;
  rec.confidence = p.confidence;
  rec.rms_level = p.rms_level;
  rec.bird_index = p.bird_index;
  rec.multi_node_critical = multiNodeConfirmed;
  rec.expects_wav = (p.total_chunks == WAV_TOTAL_CHUNKS);
  strncpy(rec.location_str, locStr, sizeof(rec.location_str) - 1);
  rec.location_pct_lake = locPctLake;
  rec.dt_ms = dtMs;

  eventLog[eventLogHead] = rec;
  eventLogHead = (eventLogHead + 1) % MAX_EVENT_LOG;
  if (eventLogCount < MAX_EVENT_LOG) eventLogCount++;

  const char* sev = multiNodeConfirmed ? "CONFIRMED MULTI-NODE CRITICAL" : "SINGLE ZONE ALERT";
  Serial.print("[ALERT] ");
  Serial.print(sev);
  Serial.print(" | Node ");
  Serial.print(rec.origin_id);
  Serial.print(" (");
  Serial.print(rec.zone_name);
  Serial.print(") [Hop ");
  Serial.print(rec.hop_count);
  Serial.print("] | ");
  Serial.print(threatTypeName(rec.threat_type));
  Serial.print(" ");
  Serial.print(rec.confidence * 100.0f, 1);
  Serial.print("% | RMS=");
  Serial.print(rec.rms_level, 1);
  if (multiNodeConfirmed) {
    Serial.print(" | LOC: ");
    Serial.print(rec.location_str);
  }
  Serial.println();

  criticalActive = multiNodeConfirmed;
  alertIndicatorUntil = millis() + (multiNodeConfirmed ? 10000UL : 4000UL);

  char l2[32], l3[32];
  snprintf(l2, sizeof(l2), "%s N%u %.0f%% H%u",
           threatTypeName(rec.threat_type), rec.origin_id, rec.confidence * 100.0f, rec.hop_count);
  snprintf(l3, sizeof(l3), "%s", multiNodeConfirmed ? rec.location_str : rec.zone_name);
  updateOled(sev, l2, l3);

  // CRITICAL TIMING RULE: Defer Telegram HTTPS until WAV chunks finish arriving (or TELEGRAM_DEFER_MS elapses)
  bool batchExpectsWav = rec.expects_wav;
  if (!pendingTelegramAlert) {
    pendingTelegramFirstMs = qp.rxMs;
  } else {
    batchExpectsWav = batchExpectsWav || pendingTelegramRecord.expects_wav;
  }
  pendingTelegramAlert = true;
  pendingTelegramRecord = rec;
  pendingTelegramRecord.expects_wav = batchExpectsWav;
  pendingTelegramSinceMs = millis();
}

// ==================== FEATURE 4: GET /latest_alert.wav ====================
void handleLatestAlertWav() {
  if (!latestAudioPcm || !audioHasData) {
    server.send(404, "text/plain", "No threat audio captured yet.");
    return;
  }

  // Construct standard 44-byte RIFF/WAV header (8,000 Hz, 16-bit, Mono PCM, 48,000 data bytes = 3.0s)
  uint8_t wavHeader[44];
  const uint32_t dataSize   = WAV_PCM_BYTES;
  const uint32_t chunkSize  = 36 + dataSize;
  const uint32_t sampleRate = WAV_SAMPLE_RATE;
  const uint16_t numCh      = 1;
  const uint16_t bitsPerSmp = 16;
  const uint32_t byteRate   = sampleRate * numCh * (bitsPerSmp / 8);
  const uint16_t blockAlign = numCh * (bitsPerSmp / 8);

  memcpy(wavHeader + 0,  "RIFF", 4);
  memcpy(wavHeader + 4,  &chunkSize, 4);
  memcpy(wavHeader + 8,  "WAVE", 4);
  memcpy(wavHeader + 12, "fmt ", 4);
  uint32_t subchunk1Size = 16;
  uint16_t audioFormat = 1;  // PCM
  memcpy(wavHeader + 16, &subchunk1Size, 4);
  memcpy(wavHeader + 20, &audioFormat, 2);
  memcpy(wavHeader + 22, &numCh, 2);
  memcpy(wavHeader + 24, &sampleRate, 4);
  memcpy(wavHeader + 28, &byteRate, 4);
  memcpy(wavHeader + 32, &blockAlign, 2);
  memcpy(wavHeader + 34, &bitsPerSmp, 2);
  memcpy(wavHeader + 36, "data", 4);
  memcpy(wavHeader + 40, &dataSize, 4);

  server.sendHeader("Cache-Control", "no-store, no-cache, must-revalidate");
  server.sendHeader("Content-Disposition", "inline; filename=\"latest_alert.wav\"");
  server.setContentLength(sizeof(wavHeader) + dataSize);
  server.send(200, "audio/wav", "");

  WiFiClient client = server.client();
  client.write(wavHeader, sizeof(wavHeader));

  // Stream in 1 KB blocks directly from the single RAM buffer (zero extra heap copy)
  size_t sent = 0;
  while (sent < dataSize && client.connected()) {
    size_t n = (dataSize - sent > 1024) ? 1024 : (dataSize - sent);
    size_t written = client.write(latestAudioPcm + sent, n);
    if (written == 0) break;
    sent += written;
    yield();
  }
}

// ==================== EMBEDDED WEB DASHBOARD ====================
const char DASHBOARD_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Acoustic Guardian — Conservation Gateway</title>
<style>
  :root { --bg:#0b1310; --card:#13201b; --border:#233830; --text:#e8f5ee; --muted:#8ea89c; --ok:#22c55e; --teal:#14b8a6; --warn:#f59e0b; --purple:#a855f7; --crit:#ef4444; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  body { background:var(--bg); color:var(--text); padding:20px; max-width:1040px; margin:auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:18px; padding-bottom:14px; border-bottom:1px solid var(--border); }
  h1 { font-size:1.35rem; letter-spacing:0.3px; }
  .meta { font-size:0.84rem; color:var(--muted); }
  .banner { display:none; background:rgba(239,68,68,0.16); border:1px solid var(--crit); color:#fecaca; padding:14px 16px; border-radius:12px; margin-bottom:18px; }
  .banner-title { font-weight:700; font-size:1.0rem; margin-bottom:6px; }
  .loc-bar { position:relative; height:10px; background:#2b1b1e; border-radius:999px; margin:10px 0 4px; overflow:visible; }
  .loc-pin { position:absolute; top:-4px; width:18px; height:18px; background:#ef4444; border:2px solid #fff; border-radius:50%; transform:translateX(-50%); transition:left 0.3s ease; }
  .loc-labels { display:flex; justify-content:space-between; font-size:0.75rem; color:#fca5a5; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; flex-wrap:wrap; }
  .badges { display:flex; gap:6px; align-items:center; }
  .badge { font-size:0.72rem; font-weight:700; padding:3px 9px; border-radius:999px; }
  .online { background:rgba(34,197,94,0.18); color:#86efac; }
  .offline { background:rgba(239,68,68,0.18); color:#fca5a5; }
  .hop0 { background:rgba(20,184,166,0.18); color:#5eead4; }
  .hop1 { background:rgba(168,85,247,0.22); color:#d8b4fe; }
  .metric { font-size:0.88rem; color:var(--muted); margin-top:5px; }
  .metric strong { color:var(--text); }
  .bird-wrap { margin-top:10px; }
  .bird-bar { height:8px; background:#1c3028; border-radius:999px; overflow:hidden; margin-top:4px; }
  .bird-fill { height:100%; background:linear-gradient(90deg,#14b8a6,#22c55e); border-radius:999px; transition:width 0.4s ease; }
  .audio-card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:20px; }
  .audio-controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-top:10px; }
  audio { flex:1; min-width:240px; height:38px; }
  .btn { background:#1e3a2f; color:#d1fae5; border:1px solid #2e5948; padding:8px 14px; border-radius:8px; font-size:0.84rem; font-weight:600; cursor:pointer; text-decoration:none; }
  .btn:hover { background:#274c3d; }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
  th, td { text-align:left; padding:10px 12px; font-size:0.85rem; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; background:#0f1a16; }
  .sev-crit { color:#fca5a5; font-weight:700; }
  .sev-warn { color:#fcd34d; font-weight:600; }
</style>
</head>
<body>
  <header>
    <div>
      <h1>🌲 Acoustic Guardian — Multi-Hop Conservation Network</h1>
      <div class="meta" id="gwMeta">Loading gateway status...</div>
    </div>
    <div class="meta">SDG 15 &bull; SDG 13 &bull; Live 2s Poll</div>
  </header>

  <div class="banner" id="critBanner">
    <div class="banner-title" id="critTitle"></div>
    <div id="critLoc" style="font-size:0.9rem;"></div>
    <div class="loc-bar"><div class="loc-pin" id="locPin" style="left:50%;"></div></div>
    <div class="loc-labels"><span>Node 1: ZONE_NORTH</span><span>Midpoint</span><span>Node 2: ZONE_LAKE</span></div>
  </div>

  <div class="grid" id="nodeGrid"></div>

  <div class="audio-card">
    <div class="row">
      <strong>🎙️ Latest 3-Second Threat Audio Evidence (8 kHz WAV)</strong>
      <span class="meta" id="audioMeta">Waiting for threat capture...</span>
    </div>
    <div class="audio-controls">
      <audio id="alertAudio" controls preload="none" src="/latest_alert.wav"></audio>
      <button class="btn" onclick="reloadWav(true)">↻ Reload Clip</button>
      <a class="btn" id="dlWav" href="/latest_alert.wav" download="latest_alert.wav">⬇ Download WAV</a>
    </div>
  </div>

  <h2 style="font-size:1.05rem;margin-bottom:10px;">Recent Acoustic Threat Detections</h2>
  <table>
    <thead><tr><th>Age</th><th>Origin / Zone</th><th>Mesh Route</th><th>Threat</th><th>Conf</th><th>RMS</th><th>Severity / Localization</th></tr></thead>
    <tbody id="eventBody"><tr><td colspan="7" style="color:#8ea89c">No threats detected yet.</td></tr></tbody>
  </table>

<script>
let lastLoadedAudioEvent = 0;

function reloadWav(autoLoad) {
  const player = document.getElementById('alertAudio');
  const ts = Date.now();
  player.src = '/latest_alert.wav?t=' + ts;
  document.getElementById('dlWav').href = '/latest_alert.wav?t=' + ts;
  if (autoLoad) player.load();
}

function birdLabel(score) {
  if (score >= 55) return 'Rich Avian Chorus';
  if (score >= 25) return 'Moderate Bird Activity';
  return 'Quiet / Low Avian Band';
}

async function refresh() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('gwMeta').textContent =
      `Gateway MAC: ${d.mac} | Wi-Fi Ch: ${d.channel} | IP: ${d.ip} | Uptime: ${d.uptime_s}s`;

    const grid = document.getElementById('nodeGrid');
    grid.innerHTML = d.nodes.map(n => {
      const hopBadge = n.seen
        ? (n.hop_count === 0
            ? `<span class="badge hop0">Direct (Hop 0)</span>`
            : `<span class="badge hop1">Relayed via N${n.sender_id} (Hop ${n.hop_count})</span>`)
        : '';
      const bScore = Math.max(0, Math.min(100, n.bird_index));
      return `
      <div class="card">
        <div class="row">
          <strong>Node ${n.id} &mdash; ${n.zone}</strong>
          <div class="badges">
            ${hopBadge}
            <span class="badge ${n.online ? 'online' : 'offline'}">${n.online ? 'ONLINE' : 'OFFLINE'}</span>
          </div>
        </div>
        <div class="metric">Ambient RMS: <strong>${n.bg_rms.toFixed(1)}</strong> | RSSI: <strong>${n.rssi} dBm</strong></div>
        <div class="metric">Last seen: <strong>${n.seen ? n.age_s + 's ago' : 'Never'}</strong></div>
        <div class="bird-wrap">
          <div class="row" style="margin-bottom:2px;">
            <span class="meta">🐦 Avian Biodiversity Score</span>
            <strong style="font-size:0.86rem;">${bScore.toFixed(1)} / 100</strong>
          </div>
          <div class="bird-bar"><div class="bird-fill" style="width:${bScore.toFixed(1)}%;"></div></div>
          <div class="meta" style="margin-top:3px;font-size:0.75rem;">${birdLabel(bScore)}</div>
        </div>
      </div>`;
    }).join('');

    // Multi-node localization banner
    const banner = document.getElementById('critBanner');
    const latestCrit = d.events.find(e => e.multi_node_critical && e.age_s < 120);
    if (latestCrit) {
      banner.style.display = 'block';
      document.getElementById('critTitle').textContent =
        `🚨 CONFIRMED MULTI-NODE CRITICAL: ${latestCrit.event} (${latestCrit.age_s}s ago)`;
      document.getElementById('critLoc').textContent =
        `Acoustic Localization: ${latestCrit.location}`;
      const pct = Math.max(4, Math.min(96, latestCrit.location_pct_lake));
      document.getElementById('locPin').style.left = pct.toFixed(1) + '%';
    } else {
      banner.style.display = 'none';
    }

    // Audio evidence status
    const am = document.getElementById('audioMeta');
    if (d.audio.has_data) {
      am.textContent =
        `Captured ${d.audio.threat} from Node ${d.audio.origin_id} (${d.audio.zone}, ${(d.audio.confidence*100).toFixed(1)}%) — ${d.audio.chunks}/${d.audio.total_chunks} chunks`;
      if (d.audio.event_id !== lastLoadedAudioEvent && d.audio.chunks >= 180) {
        lastLoadedAudioEvent = d.audio.event_id;
        reloadWav(true);
      }
    } else {
      am.textContent = 'No threat audio captured yet (triggers on alerts >= 80% confidence).';
    }

    const tbody = document.getElementById('eventBody');
    if (d.events.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="color:#8ea89c">No threats detected yet.</td></tr>';
    } else {
      tbody.innerHTML = d.events.map(e => `
        <tr>
          <td>${e.age_s}s ago</td>
          <td>Node ${e.origin_id} (${e.zone})</td>
          <td><span class="badge ${e.hop_count === 0 ? 'hop0' : 'hop1'}">${e.hop_count === 0 ? 'Hop 0' : 'Hop ' + e.hop_count + ' (N' + e.sender_id + ')'}</span></td>
          <td><strong>${e.event}</strong></td>
          <td>${(e.confidence * 100).toFixed(1)}%</td>
          <td>${e.rms.toFixed(0)}</td>
          <td class="${e.multi_node_critical ? 'sev-crit' : 'sev-warn'}">
            ${e.multi_node_critical ? 'CONFIRMED MULTI-NODE CRITICAL — ' + e.location : 'SINGLE_ZONE_ALERT'}
          </td>
        </tr>
      `).join('');
    }
  } catch (err) {
    console.error(err);
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
)rawliteral";

void handleApiStatus() {
  uint32_t now = millis();
  String json = "{";
  json += "\"mac\":\"" + WiFi.macAddress() + "\",";
  json += "\"channel\":" + String(WiFi.channel()) + ",";
  json += "\"ip\":\"" + (wifiConnected ? WiFi.localIP().toString() : WiFi.softAPIP().toString()) + "\",";
  json += "\"uptime_s\":" + String(now / 1000UL) + ",";

  // Consistent snapshot of latest audio evidence metadata
  bool aHas = false;
  uint32_t aEvt = 0;
  uint8_t aOrig = 0, aThreat = THREAT_NONE;
  float aConf = 0.0f;
  uint16_t aChunks = 0;
  char aZone[16];
  portENTER_CRITICAL(&audioMux);
  aHas = audioHasData;
  aEvt = audioEventId;
  aOrig = audioOriginId;
  aThreat = audioThreatType;
  aConf = audioConfidence;
  aChunks = audioChunksReceived;
  strncpy(aZone, audioZoneName, sizeof(aZone) - 1);
  aZone[sizeof(aZone) - 1] = '\0';
  portEXIT_CRITICAL(&audioMux);

  json += "\"audio\":{";
  json += "\"has_data\":" + String(aHas ? "true" : "false") + ",";
  json += "\"event_id\":" + String((unsigned long)aEvt) + ",";
  json += "\"origin_id\":" + String((int)aOrig) + ",";
  json += "\"zone\":\"" + jsonEscape(aZone) + "\",";
  json += "\"threat\":\"" + String(threatTypeName(aThreat)) + "\",";
  json += "\"confidence\":" + String(aConf, 3) + ",";
  json += "\"chunks\":" + String((int)aChunks) + ",";
  json += "\"total_chunks\":" + String(WAV_TOTAL_CHUNKS);
  json += "},";

  json += "\"nodes\":[";
  for (int id = 1; id <= 2; id++) {
    if (id > 1) json += ",";
    const NodeStatus& n = nodes[id];
    bool online = n.seen && ((now - n.last_seen_ms) <= NODE_OFFLINE_TIMEOUT_MS);
    uint32_t age_s = n.seen ? ((now - n.last_seen_ms) / 1000UL) : 0;
    const char* zone = n.seen ? n.zone_name : (id == 1 ? "ZONE_NORTH" : "ZONE_LAKE");

    json += "{";
    json += "\"id\":" + String(id) + ",";
    json += "\"zone\":\"" + jsonEscape(zone) + "\",";
    json += "\"seen\":" + String(n.seen ? "true" : "false") + ",";
    json += "\"online\":" + String(online ? "true" : "false") + ",";
    json += "\"bg_rms\":" + String(n.bg_rms, 1) + ",";
    json += "\"bird_index\":" + String(n.latest_bird_index, 1) + ",";
    json += "\"hop_count\":" + String((int)n.last_hop_count) + ",";
    json += "\"sender_id\":" + String((int)n.last_sender_id) + ",";
    json += "\"age_s\":" + String(age_s) + ",";
    json += "\"rssi\":" + String(n.rssi);
    json += "}";
  }
  json += "],\"events\":[";

  for (int i = 0; i < eventLogCount; i++) {
    if (i > 0) json += ",";
    int idx = (eventLogHead - 1 - i + MAX_EVENT_LOG) % MAX_EVENT_LOG;
    const EventRecord& e = eventLog[idx];
    uint32_t age_s = (now - e.timestamp_ms) / 1000UL;
    json += "{";
    json += "\"age_s\":" + String(age_s) + ",";
    json += "\"origin_id\":" + String((int)e.origin_id) + ",";
    json += "\"sender_id\":" + String((int)e.sender_id) + ",";
    json += "\"hop_count\":" + String((int)e.hop_count) + ",";
    json += "\"zone\":\"" + jsonEscape(e.zone_name) + "\",";
    json += "\"event\":\"" + String(threatTypeName(e.threat_type)) + "\",";
    json += "\"confidence\":" + String(e.confidence, 3) + ",";
    json += "\"rms\":" + String(e.rms_level, 1) + ",";
    json += "\"bird_index\":" + String(e.bird_index, 1) + ",";
    json += "\"multi_node_critical\":" + String(e.multi_node_critical ? "true" : "false") + ",";
    json += "\"location\":\"" + jsonEscape(e.location_str) + "\",";
    json += "\"location_pct_lake\":" + String(e.location_pct_lake, 1) + ",";
    json += "\"dt_ms\":" + String(e.dt_ms);
    json += "}";
  }
  json += "]}";
  server.send(200, "application/json", json);
}

// ==================== SETUP & MAIN LOOP ====================
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n================================================");
  Serial.println("ESP32 Acoustic Guardian — Central Gateway (Node 3)");

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
#if ENABLE_BUZZER
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
#endif

#ifdef ENABLE_OLED
  Wire.begin(OLED_SDA, OLED_SCL);
  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    updateOled("Booting Gateway...", "Connecting Wi-Fi...", "");
  }
#endif

  memset(nodes, 0, sizeof(nodes));
  memset(gwDedup, 0, sizeof(gwDedup));
  memset(audioChunkBitmap, 0, sizeof(audioChunkBitmap));

  // Allocate ONLY ONE reusable 48,000-byte RAM buffer for latest 3.0s WAV audio evidence
  latestAudioPcm = (uint8_t*)heap_caps_malloc(WAV_PCM_BYTES, MALLOC_CAP_8BIT);
  if (!latestAudioPcm) {
    Serial.println("[ERROR] Failed to allocate 48 KB latestAudioPcm buffer!");
  } else {
    memset(latestAudioPcm, 0, WAV_PCM_BYTES);
    Serial.println("[WAV] Allocated single 48,000-byte (3.0s @ 8 kHz) evidence buffer.");
  }

  rxQueue = xQueueCreate(24, sizeof(QueuedPacket));

  // Wi-Fi STA + AP mode so ESP-NOW, Web Dashboard, and Telegram coexist on one radio channel
  WiFi.mode(WIFI_AP_STA);
  if (strcmp(WIFI_SSID, "YOUR_WIFI_SSID") != 0 && WIFI_SSID[0] != '\0') {
    Serial.print("[WIFI] Connecting to ");
    Serial.println(WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    unsigned long start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 12000) {
      delay(300);
      Serial.print(".");
    }
    Serial.println();
    wifiConnected = (WiFi.status() == WL_CONNECTED);
  }

  if (wifiConnected) {
    Serial.print("[WIFI] Connected! Dashboard: http://");
    Serial.println(WiFi.localIP());
  } else {
    WiFi.softAP(FALLBACK_AP_SSID, FALLBACK_AP_PASS, 1);
    Serial.print("[WIFI] Fallback AP started: ");
    Serial.print(FALLBACK_AP_SSID);
    Serial.print(" | Dashboard: http://");
    Serial.println(WiFi.softAPIP());
  }

  Serial.print("[PAIRING] Gateway MAC Address : ");
  Serial.println(WiFi.macAddress());
  Serial.print("[PAIRING] Active Wi-Fi Channel: ");
  Serial.println(WiFi.channel());
  Serial.print("[PAIRING] GuardianPacket Size : ");
  Serial.print(sizeof(GuardianPacket));
  Serial.println(" bytes");
  Serial.println("  -> Copy MAC & Channel into edge_node.ino!");

  if (esp_now_init() != ESP_OK) {
    Serial.println("[ERROR] esp_now_init() failed!");
  } else {
    esp_now_register_recv_cb(onEspNowRecv);
    Serial.println("[ESP-NOW] Multi-Hop Receiver active.");
  }

  server.on("/", []() { server.send_P(200, "text/html", DASHBOARD_HTML); });
  server.on("/api/status", handleApiStatus);
  server.on("/latest_alert.wav", HTTP_GET, handleLatestAlertWav);
  server.begin();

  char ipLine[32], chLine[32];
  String ipStr = wifiConnected ? WiFi.localIP().toString() : WiFi.softAPIP().toString();
  snprintf(ipLine, sizeof(ipLine), "IP: %s", ipStr.c_str());
  snprintf(chLine, sizeof(chLine), "ESP-NOW Ch: %d", WiFi.channel());
  updateOled("Gateway Ready", ipLine, chLine);
}

void loop() {
  server.handleClient();

  QueuedPacket qp;
  while (xQueueReceive(rxQueue, &qp, 0) == pdTRUE) {
    processQueuedPacket(qp);
  }

  // Deferred Telegram dispatch: waits until all 240 WAV chunks arrive OR 1200 ms elapses
  // so HTTPS TLS handshake never blocks incoming ESP-NOW audio evidence chunks!
  if (pendingTelegramAlert) {
    bool noWavNeeded = !pendingTelegramRecord.expects_wav;
    // Only count a WAV as complete if its stream started AFTER this alert batch began
    bool freshStream = (audioStreamStartMs != 0) &&
                       ((int32_t)(audioStreamStartMs - pendingTelegramFirstMs) >= 0);
    bool wavComplete = (audioHasData && freshStream && audioChunksReceived >= WAV_TOTAL_CHUNKS);
    bool timedOut    = (millis() - pendingTelegramSinceMs >= TELEGRAM_DEFER_MS);
    if (noWavNeeded || wavComplete || timedOut) {
      pendingTelegramAlert = false;
      if (!noWavNeeded) {
        Serial.print("[WAV RX] Event ");
        Serial.print(audioEventId);
        Serial.print(" chunks=");
        Serial.print(audioChunksReceived);
        Serial.print("/");
        Serial.print(WAV_TOTAL_CHUNKS);
        Serial.println(wavComplete ? " (COMPLETE)" : " (TIMEOUT)");
      }
      sendTelegramAlert(pendingTelegramRecord);
    }
  }

  // Non-blocking visual/audio alert indicator
  unsigned long now = millis();
  if (now < alertIndicatorUntil) {
    bool pulse = ((now / (criticalActive ? 150UL : 400UL)) % 2) == 0;
    digitalWrite(LED_PIN, pulse ? HIGH : LOW);
#if ENABLE_BUZZER
    digitalWrite(BUZZER_PIN, (criticalActive && pulse) ? HIGH : LOW);
#endif
  } else {
    digitalWrite(LED_PIN, LOW);
#if ENABLE_BUZZER
    digitalWrite(BUZZER_PIN, LOW);
#endif
  }
}
