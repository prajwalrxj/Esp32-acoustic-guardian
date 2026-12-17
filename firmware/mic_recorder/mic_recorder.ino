/*
 * ESP32 Acoustic Guardian — INMP441 USB Serial Audio Recorder
 * Captures 16 kHz mono int16 audio using the EXACT same I2S + >> 13 + DC-removal
 * pipeline as edge_node.ino, and streams framed packets over 921600-baud USB Serial
 * to python_training/record_from_esp32.py.
 *
 * IMPORTANT: The bit shift below MUST match edge_node.ino (currently >> 13) so the
 * recordings used for retraining have the same level, noise floor and clipping
 * behaviour as what the edge node actually hears.
 *
 * Verified Hardware Pinout (identical to edge_node.ino):
 *   VDD -> 3.3V, GND -> GND, L/R -> GND
 *   SD  -> GPIO 33, WS -> GPIO 25, SCK -> GPIO 32
 */

#include <driver/i2s.h>
#include <stdint.h>

#define I2S_SD      33
#define I2S_WS      25
#define I2S_SCK     32
#define I2S_PORT    I2S_NUM_0

#define SAMPLE_RATE 16000
#define FRAME_LEN   256   // 16 ms per frame (512 bytes payload)
#define I2S_SHIFT   13    // MUST match edge_node.ino (rawBuffer[i] >>= 13)

static const uint8_t SYNC_HEADER[4] = { 0xAA, 0x55, 0xAA, 0x55 };
int32_t rawBuffer[FRAME_LEN];
int16_t outBuffer[FRAME_LEN];

void setup() {
  Serial.begin(921600);
  delay(500);

  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = 0,
    .dma_buf_count = 8,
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

void loop() {
  size_t bytesIn = 0;
  esp_err_t res = i2s_read(I2S_PORT, rawBuffer, sizeof(rawBuffer), &bytesIn, portMAX_DELAY);
  if (res != ESP_OK || bytesIn != sizeof(rawBuffer)) return;

  // Identical conditioning to edge_node.ino: >> 13 and subtract frame DC mean
  int64_t sum = 0;
  for (int i = 0; i < FRAME_LEN; i++) {
    rawBuffer[i] >>= I2S_SHIFT;
    sum += rawBuffer[i];
  }
  int32_t mean = (int32_t)(sum / FRAME_LEN);

  for (int i = 0; i < FRAME_LEN; i++) {
    int32_t clean = rawBuffer[i] - mean;
    if (clean > 32767) clean = 32767;
    if (clean < -32768) clean = -32768;
    outBuffer[i] = (int16_t)clean;
  }

  // Write 4-byte sync header + 512-byte int16 audio frame
  Serial.write(SYNC_HEADER, 4);
  Serial.write((const uint8_t*)outBuffer, sizeof(outBuffer));
}
