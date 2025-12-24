#include <WiFi.h>
#include <WebSocketsClient.h>
#include "AudioTools.h"
#include <math.h>
#include "Base64.h"

// ========= USER SETTINGS =========
const char* WIFI_SSID = "Sin Ruf";
const char* WIFI_PASS = "20142021";

// backend server (PC IP)
const char* SERVER_HOST = "192.168.0.110";   
const int   SERVER_PORT = 8000;
const char* WS_PATH     = "/ws/audio";

// Enable loudness graph on Serial Plotter
#define ENABLE_SERIAL_PLOTTER 1

// ========= AUDIO SETTINGS =========
const int sampleRate = 16000;
const int channels   = 1;
const int bitsPerSample = 32;

// I2S pins for XVF3800 + XIAO ESP32S3
const int I2S_BCK_PIN     = 8;
const int I2S_WS_PIN      = 7;
const int I2S_DATA_RX_PIN = 43;

// Send chunk size (samples). 512 samples = 32ms at 16kHz
const int CHUNK_SAMPLES = 512;

// Loudness smoothing
float envelope = 0.0f;
const float alpha = 0.02f;
const float silenceDb = -40.0f;

// ========= Objects =========
AudioInfo info(sampleRate, channels, bitsPerSample);
I2SStream i2s;
I2SConfig cfg;
WebSocketsClient ws;

// PCM buffer for sending (int16)
int16_t pcm16_buf[CHUNK_SAMPLES];

void setup() {
  Serial.begin(115200);
  AudioLogger::instance().begin(Serial, AudioLogger::Error);

  // Wi-Fi
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(300);

  // WebSocket
  ws.begin(SERVER_HOST, SERVER_PORT, WS_PATH);
  ws.setReconnectInterval(2000);

  // I2S RX setup
  cfg = i2s.defaultConfig(RX_MODE);
  cfg.copyFrom(info);
  cfg.pin_bck     = I2S_BCK_PIN;
  cfg.pin_ws      = I2S_WS_PIN;
  cfg.pin_data_rx = I2S_DATA_RX_PIN;
  cfg.is_master   = true;
  i2s.begin(cfg);
}

void loop() {
  ws.loop();

  // Read CHUNK_SAMPLES samples from I2S
  for (int i = 0; i < CHUNK_SAMPLES; i++) {
    int32_t sample32 = 0;
    size_t n = i2s.readBytes((uint8_t*)&sample32, sizeof(sample32));
    if (n != sizeof(sample32)) return;

    // Convert 32-bit -> 16-bit PCM
    int16_t s16 = (int16_t)(sample32 >> 16);
    pcm16_buf[i] = s16;

#if ENABLE_SERIAL_PLOTTER
    float x = fabsf((float)s16 / 32768.0f);
    envelope = (1.0f - alpha) * envelope + alpha * x;
#endif
  }

#if ENABLE_SERIAL_PLOTTER
  float db = 20.0f * log10f(envelope + 1e-6f);
  if (db < silenceDb) Serial.println(0);
  else Serial.println(db);
#endif

  // Send PCM chunk to backend
  if (ws.isConnected()) {
    // base64 encode bytes
    String b64 = base64::encode((uint8_t*)pcm16_buf, sizeof(pcm16_buf));
    ws.sendTXT(b64);
  }
}
