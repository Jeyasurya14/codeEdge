/*
 * ============================================================
 *  CogEdge — Advanced Edition
 *  Cognitive Edge-Based Emotion-Aware Speech Signal Processing
 *  for Real-Time Mental Health Risk Prediction
 *
 *  CYCLE:
 *    [1] SPEAK  — "Speak now" prompt, record 4 seconds of audio
 *    [2] PROCESS — FFT → MFCC → Classify → Risk score
 *    [3] RESULT  — Show emotion + risk on OLED + LED + buzzer
 *    [4] COUNTDOWN — 10-second timer shown on OLED, then restart
 *
 *  Hardware : ESP32 DevKit C (ESP32-WROOM-32)
 *  Mic      : INMP441 I2S Digital MEMS Microphone
 *  Display  : SSD1306 OLED 128×64 (I2C @ 0x3C)
 *  LEDs     : Green (GPIO 2) | Yellow (GPIO 4) | Red (GPIO 26)
 *  Buzzer   : Active Buzzer (GPIO 12)
 *
 *  Libraries (Arduino Library Manager):
 *    - Adafruit SSD1306
 *    - Adafruit GFX Library
 *    - arduinoFFT (by Enrique Condes)
 *    - WiFi / WebServer (built-in ESP32 core)
 *    - driver/i2s (built-in ESP32 core)
 * ============================================================
 */

// ─── WIFI CREDENTIALS ────────────────────────────────────────────────────────
const char* WIFI_SSID     = "jio";
const char* WIFI_PASSWORD = "Surya@wifi";

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <arduinoFFT.h>
#include <driver/i2s.h>
#include <math.h>

// ─── DSP CONSTANTS ────────────────────────────────────────────────────────────
#define SAMPLE_RATE        16000
#define SAMPLES            1024
#define NUM_MFCC           13
#define NUM_MEL_FILTERS    26
#define MEL_LOW_FREQ       80.0f
#define MEL_HIGH_FREQ      8000.0f

// ─── TIMING ───────────────────────────────────────────────────────────────────
#define SPEAK_DURATION_MS  4000    // How long to record speech
#define RESULT_HOLD_MS     3000    // How long to show result before countdown
#define COUNTDOWN_SECS     10      // Countdown before next cycle

// ─── I2S PINS ─────────────────────────────────────────────────────────────────
#define I2S_PORT     I2S_NUM_0
#define I2S_SCK_PIN  14
#define I2S_WS_PIN   27
#define I2S_SD_PIN   25

// ─── GPIO PINS ────────────────────────────────────────────────────────────────
#define LED_GREEN    2
#define LED_YELLOW   4
#define LED_RED      26
#define BUZZER_PIN   12

// ─── OLED ─────────────────────────────────────────────────────────────────────
#define OLED_WIDTH   128
#define OLED_HEIGHT  64
#define OLED_ADDR    0x3C
#define OLED_RESET   -1

// ─── STATE MACHINE ────────────────────────────────────────────────────────────
enum SystemState {
  STATE_SPEAK,
  STATE_PROCESS,
  STATE_RESULT,
  STATE_COUNTDOWN
};

// ─── OBJECTS ──────────────────────────────────────────────────────────────────
Adafruit_SSD1306 oled(OLED_WIDTH, OLED_HEIGHT, &Wire, OLED_RESET);
WebServer        server(80);

// ─── FFT BUFFERS ──────────────────────────────────────────────────────────────
double vReal[SAMPLES];
double vImag[SAMPLES];
ArduinoFFT<double> FFT = ArduinoFFT<double>(vReal, vImag, SAMPLES, SAMPLE_RATE);

// ─── MEL FILTERBANK ───────────────────────────────────────────────────────────
float melFilterbank[NUM_MEL_FILTERS][SAMPLES / 2 + 1];

// ─── RESULT VARIABLES ─────────────────────────────────────────────────────────
volatile float  g_f0          = 0.0f;
volatile float  g_rms         = -30.0f;
volatile float  g_zcr         = 0.0f;
volatile float  g_jitter      = 0.0f;
volatile float  g_shimmer     = 0.0f;
volatile float  g_hnr         = 15.0f;
volatile float  g_spectCent   = 1000.0f;
volatile float  g_pitchVar    = 0.0f;
volatile float  g_mfcc[NUM_MFCC];
volatile float  g_emotionScores[6];
volatile int    g_dominantEmotion = 0;
volatile float  g_riskScore   = 0.0f;
volatile int    g_riskLevel   = 0;   // 0=LOW 1=MODERATE 2=HIGH
volatile bool   g_dataReady   = false;

// ─── CYCLE COUNTERS ───────────────────────────────────────────────────────────
volatile int    g_cycleCount  = 0;

// ─── CONSTANTS ────────────────────────────────────────────────────────────────
const char* EMOTION_NAMES[] = { "Neutral", "Calm", "Anxious", "Stressed", "Depressed", "Agitated" };
const char* RISK_LABELS[]   = { "LOW", "MODERATE", "HIGH" };
const char* RISK_EMOJI[]    = { ":)", ":/", ":(" };

// ─── HELPERS ──────────────────────────────────────────────────────────────────
static inline float hzToMel(float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); }
static inline float melToHz(float mel) { return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f); }

// =============================================================================
//  buzzerBeep(count, onMs, offMs)
//  Non-blocking style buzzer helper
// =============================================================================
void buzzerBeep(int count, int onMs, int offMs) {
  for (int i = 0; i < count; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delay(onMs);
    digitalWrite(BUZZER_PIN, LOW);
    if (i < count - 1) delay(offMs);
  }
}

// =============================================================================
//  ledsOff() / setLED()
// =============================================================================
void ledsOff() {
  digitalWrite(LED_GREEN,  LOW);
  digitalWrite(LED_YELLOW, LOW);
  digitalWrite(LED_RED,    LOW);
}

void setLED(int level) {
  ledsOff();
  if      (level == 0) digitalWrite(LED_GREEN,  HIGH);
  else if (level == 1) digitalWrite(LED_YELLOW, HIGH);
  else                 digitalWrite(LED_RED,    HIGH);
}

// =============================================================================
//  buildMelFilterbank()
// =============================================================================
void buildMelFilterbank() {
  int   numBins = SAMPLES / 2 + 1;
  float melLow  = hzToMel(MEL_LOW_FREQ);
  float melHigh = hzToMel(MEL_HIGH_FREQ);

  float melPoints[NUM_MEL_FILTERS + 2];
  for (int m = 0; m < NUM_MEL_FILTERS + 2; m++)
    melPoints[m] = melLow + m * (melHigh - melLow) / (NUM_MEL_FILTERS + 1);

  int binPoints[NUM_MEL_FILTERS + 2];
  for (int m = 0; m < NUM_MEL_FILTERS + 2; m++) {
    float hz = melToHz(melPoints[m]);
    binPoints[m] = constrain((int)roundf(hz * SAMPLES / SAMPLE_RATE), 0, numBins - 1);
  }

  memset(melFilterbank, 0, sizeof(melFilterbank));
  for (int m = 0; m < NUM_MEL_FILTERS; m++) {
    int lo = binPoints[m], ctr = binPoints[m + 1], hi = binPoints[m + 2];
    for (int k = lo; k <= ctr; k++) if (ctr != lo) melFilterbank[m][k] = (float)(k - lo) / (ctr - lo);
    for (int k = ctr; k <= hi; k++) if (hi != ctr)  melFilterbank[m][k] = (float)(hi - k) / (hi - ctr);
  }
  Serial.println(F("[OK] Mel filterbank built"));
}

// =============================================================================
//  initI2S()
// =============================================================================
void initI2S() {
  i2s_config_t cfg = {
    .mode                 = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate          = SAMPLE_RATE,
    .bits_per_sample      = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format       = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags     = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count        = 8,
    .dma_buf_len          = 64,
    .use_apll             = false,
    .tx_desc_auto_clear   = false,
    .fixed_mclk           = 0
  };
  i2s_pin_config_t pins = {
    .bck_io_num   = I2S_SCK_PIN,
    .ws_io_num    = I2S_WS_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num  = I2S_SD_PIN
  };
  i2s_driver_install(I2S_PORT, &cfg, 0, NULL);
  i2s_set_pin(I2S_PORT, &pins);
  i2s_zero_dma_buffer(I2S_PORT);
  Serial.println(F("[OK] I2S initialized @ 16kHz"));
}

// =============================================================================
//  captureAudio()  — reads SAMPLES from I2S into vReal[]
// =============================================================================
bool captureAudio() {
  int32_t rawBuf[SAMPLES];
  size_t  bytesRead = 0;
  esp_err_t err = i2s_read(I2S_PORT, rawBuf, sizeof(rawBuf), &bytesRead, pdMS_TO_TICKS(2000));
  if (err != ESP_OK || bytesRead == 0) {
    Serial.println(F("[ERR] I2S read failed"));
    return false;
  }
  int n = bytesRead / sizeof(int32_t);
  for (int i = 0; i < n; i++) {
    vReal[i] = (double)(rawBuf[i] >> 8) / (double)0x7FFFFF;
    vImag[i] = 0.0;
  }
  for (int i = n; i < SAMPLES; i++) { vReal[i] = 0.0; vImag[i] = 0.0; }
  Serial.printf("[I2S] Captured %d samples\n", n);
  return true;
}

// =============================================================================
//  extractFeatures()
// =============================================================================
void extractFeatures() {
  // RMS
  double sumSq = 0.0;
  for (int i = 0; i < SAMPLES; i++) sumSq += vReal[i] * vReal[i];
  double rmsLin = sqrt(sumSq / SAMPLES);
  g_rms = (rmsLin > 1e-10) ? (float)(20.0 * log10(rmsLin)) : -60.0f;

  // ZCR
  int zc = 0;
  for (int i = 1; i < SAMPLES; i++)
    if ((vReal[i] >= 0.0) != (vReal[i-1] >= 0.0)) zc++;
  g_zcr = (float)zc * ((float)SAMPLE_RATE / SAMPLES);

  // Hamming window
  for (int i = 0; i < SAMPLES; i++)
    vReal[i] *= 0.54 - 0.46 * cos(2.0 * PI * i / (SAMPLES - 1));

  // FFT
  FFT.compute(FFTDirection::Forward);
  FFT.complexToMagnitude();

  // F0
  double maxMag = 0.0; int peakBin = 5;
  for (int k = 5; k <= 32; k++)
    if (vReal[k] > maxMag) { maxMag = vReal[k]; peakBin = k; }
  g_f0 = (maxMag > 0.001) ? (float)peakBin * SAMPLE_RATE / SAMPLES : 0.0f;

  // Spectral Centroid
  double sM = 0.0, sMF = 0.0;
  for (int k = 1; k < SAMPLES / 2; k++) {
    double freq = (double)k * SAMPLE_RATE / SAMPLES;
    sM += vReal[k]; sMF += freq * vReal[k];
  }
  g_spectCent = (sM > 1e-10) ? (float)(sMF / sM) : 1000.0f;

  // Jitter
  float periods[8]; int pCount = 0;
  for (int k = max(2, peakBin - 3); k <= min(SAMPLES / 2 - 2, peakBin + 3) && pCount < 8; k++)
    if (vReal[k] > 0.0001) periods[pCount++] = 1.0f / ((float)k * SAMPLE_RATE / SAMPLES);
  if (pCount >= 2) {
    float mp = 0; for (int i = 0; i < pCount; i++) mp += periods[i]; mp /= pCount;
    float jSum = 0; for (int i = 0; i < pCount; i++) jSum += fabsf(periods[i] - mp);
    g_jitter = (g_f0 > 1.0f) ? (jSum / pCount) / mp * 100.0f : 0.0f;
  } else g_jitter = 0.0f;

  // Shimmer
  float ampVals[5]; int aCount = 0;
  for (int k = max(1, peakBin - 2); k <= min(SAMPLES / 2 - 1, peakBin + 2) && aCount < 5; k++)
    ampVals[aCount++] = (float)vReal[k];
  if (aCount >= 2) {
    float ma = 0; for (int i = 0; i < aCount; i++) ma += ampVals[i]; ma /= aCount;
    float sSum = 0; for (int i = 0; i < aCount; i++) sSum += fabsf(ampVals[i] - ma);
    g_shimmer = (ma > 1e-6) ? sSum / aCount / ma * 100.0f : 0.0f;
  } else g_shimmer = 0.0f;

  // HNR
  double hP = vReal[peakBin] * vReal[peakBin];
  int h2 = peakBin * 2;
  if (h2 < SAMPLES / 2) hP += vReal[h2] * vReal[h2];
  double tP = 0; for (int k = 1; k < SAMPLES / 2; k++) tP += vReal[k] * vReal[k];
  double nP = max(tP - hP, 1e-10);
  g_hnr = (hP > 1e-10) ? constrain((float)(10.0 * log10(hP / nP)), -10.0f, 35.0f) : 0.0f;
  g_pitchVar = g_jitter;

  Serial.printf("[FEAT] F0=%.1fHz RMS=%.1fdB ZCR=%.1f Jit=%.2f%% HNR=%.1fdB\n",
                g_f0, g_rms, g_zcr, g_jitter, g_hnr);
}

// =============================================================================
//  computeMFCC()
// =============================================================================
void computeMFCC() {
  float melEnergies[NUM_MEL_FILTERS];
  for (int m = 0; m < NUM_MEL_FILTERS; m++) {
    float e = 0.0f;
    for (int k = 0; k <= SAMPLES / 2; k++) e += melFilterbank[m][k] * (float)vReal[k];
    melEnergies[m] = logf(e + 1e-6f);
  }
  float norm = sqrtf(2.0f / NUM_MEL_FILTERS);
  for (int n = 0; n < NUM_MFCC; n++) {
    float sum = 0.0f;
    for (int m = 0; m < NUM_MEL_FILTERS; m++)
      sum += melEnergies[m] * cosf(PI * n * (2.0f * m + 1.0f) / (2.0f * NUM_MEL_FILTERS));
    g_mfcc[n] = norm * sum;
  }
  Serial.printf("[MFCC] c1=%.2f c2=%.2f c3=%.2f\n", g_mfcc[0], g_mfcc[1], g_mfcc[2]);
}

// =============================================================================
//  classifyEmotion()
// =============================================================================
void classifyEmotion() {
  float scores[6] = {0};
  float f0N  = constrain((g_f0 - 80.0f) / 220.0f,   0, 1);
  float rmsN = constrain((g_rms + 30.0f) / 20.0f,    0, 1);
  float zN   = constrain(g_zcr / 300.0f,              0, 1);
  float jN   = constrain(g_jitter / 5.0f,             0, 1);
  float hN   = constrain((g_hnr - 5.0f) / 25.0f,     0, 1);
  float cN   = constrain((g_spectCent - 500.0f) / 2500.0f, 0, 1);
  float shN  = constrain(g_shimmer / 6.0f,            0, 1);

  scores[0] = 0.5f*(1-fabsf(rmsN-0.5f)) + 0.3f*(1-fabsf(f0N-0.5f)) + 0.2f*(1-jN);
  scores[1] = 0.4f*hN + 0.3f*(1-zN) + 0.2f*(1-jN) + 0.1f*(1-fabsf(rmsN-0.4f));
  scores[2] = 0.35f*f0N + 0.30f*zN + 0.20f*jN + 0.15f*cN;
  scores[3] = 0.30f*jN + 0.25f*shN + 0.25f*zN + 0.20f*f0N;
  scores[4] = 0.35f*(1-rmsN) + 0.30f*(1-f0N) + 0.20f*(1-hN) + 0.15f*(1-zN);
  scores[5] = 0.40f*zN + 0.30f*f0N + 0.30f*shN;

  float mx = scores[0];
  for (int i = 1; i < 6; i++) if (scores[i] > mx) mx = scores[i];
  float expSum = 0; float expS[6];
  for (int i = 0; i < 6; i++) { expS[i] = expf(scores[i] - mx); expSum += expS[i]; }

  int dom = 0;
  for (int i = 0; i < 6; i++) {
    g_emotionScores[i] = expS[i] / expSum;
    if (g_emotionScores[i] > g_emotionScores[dom]) dom = i;
  }
  g_dominantEmotion = dom;
  Serial.printf("[EMO] %s (%.1f%%)\n", EMOTION_NAMES[dom], g_emotionScores[dom] * 100);
}

// =============================================================================
//  predictRisk()
// =============================================================================
void predictRisk() {
  float jN  = constrain(g_jitter / 5.0f, 0, 1);
  float shN = constrain(g_shimmer / 6.0f, 0, 1);
  float hN  = constrain((g_hnr - 5.0f) / 25.0f, 0, 1);
  float pN  = constrain(g_pitchVar / 5.0f, 0, 1);

  float risk = 0.25f*jN + 0.20f*shN + 0.15f*(1-hN) + 0.15f*pN
             + 0.15f*g_emotionScores[3] + 0.10f*g_emotionScores[4];

  g_riskScore = constrain(risk, 0, 1) * 100.0f;
  g_riskLevel = (g_riskScore < 35) ? 0 : (g_riskScore < 65) ? 1 : 2;

  Serial.printf("[RISK] Score=%.1f Level=%s\n", g_riskScore, RISK_LABELS[g_riskLevel]);
}

// =============================================================================
//  OLED SCREENS
// =============================================================================

// ── Screen: SPEAK NOW ────────────────────────────────────────────────────────
void oledSpeakScreen(unsigned long elapsed_ms) {
  oled.clearDisplay();

  // Title bar
  oled.fillRect(0, 0, 128, 12, SSD1306_WHITE);
  oled.setTextColor(SSD1306_BLACK);
  oled.setTextSize(1);
  oled.setCursor(20, 2);
  oled.print(F("SPEAK NOW"));

  oled.setTextColor(SSD1306_WHITE);

  // Mic icon (simple)
  oled.drawRoundRect(56, 16, 16, 22, 4, SSD1306_WHITE);
  oled.fillRoundRect(58, 18, 12, 14, 3, SSD1306_WHITE);
  oled.drawLine(64, 38, 64, 44, SSD1306_WHITE);
  oled.drawLine(58, 44, 70, 44, SSD1306_WHITE);

  // Recording bar
  int barW = (int)(elapsed_ms * 116UL / SPEAK_DURATION_MS);
  barW = constrain(barW, 0, 116);
  oled.drawRect(6, 52, 116, 8, SSD1306_WHITE);
  oled.fillRect(7, 53, barW, 6, SSD1306_WHITE);

  // Cycle counter
  oled.setCursor(0, 57);
  oled.printf("#%d", g_cycleCount + 1);

  oled.display();
}

// ── Screen: PROCESSING ───────────────────────────────────────────────────────
void oledProcessingScreen(const char* step) {
  oled.clearDisplay();

  oled.fillRect(0, 0, 128, 12, SSD1306_WHITE);
  oled.setTextColor(SSD1306_BLACK);
  oled.setTextSize(1);
  oled.setCursor(14, 2);
  oled.print(F("ANALYZING..."));
  oled.setTextColor(SSD1306_WHITE);

  // Spinner dots (simple animation based on millis)
  int dot = (millis() / 300) % 4;
  for (int i = 0; i < 4; i++) {
    if (i == dot) oled.fillCircle(44 + i * 12, 32, 4, SSD1306_WHITE);
    else          oled.drawCircle(44 + i * 12, 32, 4, SSD1306_WHITE);
  }

  oled.setCursor(0, 48);
  oled.print(step);
  oled.display();
}

// ── Screen: RESULT ───────────────────────────────────────────────────────────
void oledResultScreen() {
  oled.clearDisplay();

  // Top bar: emotion name
  oled.fillRect(0, 0, 128, 14, SSD1306_WHITE);
  oled.setTextColor(SSD1306_BLACK);
  oled.setTextSize(1);
  // Center emotion name
  int nameLen = strlen(EMOTION_NAMES[g_dominantEmotion]);
  int nameX   = (128 - nameLen * 6) / 2;
  oled.setCursor(nameX, 3);
  oled.print(EMOTION_NAMES[g_dominantEmotion]);

  oled.setTextColor(SSD1306_WHITE);

  // Confidence %
  oled.setCursor(0, 17);
  oled.printf("Conf: %.0f%%", g_emotionScores[g_dominantEmotion] * 100);

  // F0 and HNR
  oled.setCursor(0, 27);
  oled.printf("F0:%.0fHz HNR:%.0fdB", g_f0, g_hnr);

  // Risk label (big)
  oled.setTextSize(2);
  const char* rlabel = RISK_LABELS[g_riskLevel];
  int rlx = (128 - strlen(rlabel) * 12) / 2;
  oled.setCursor(rlx, 38);
  if (g_riskLevel == 2) {
    // Invert big text for HIGH risk
    oled.fillRect(rlx - 2, 36, strlen(rlabel)*12 + 4, 18, SSD1306_WHITE);
    oled.setTextColor(SSD1306_BLACK);
  }
  oled.print(rlabel);
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);

  // Risk bar
  oled.drawRect(0, 56, 128, 8, SSD1306_WHITE);
  int barW = constrain((int)(g_riskScore * 126 / 100), 0, 126);
  oled.fillRect(1, 57, barW, 6, SSD1306_WHITE);

  oled.display();
}

// ── Screen: COUNTDOWN ────────────────────────────────────────────────────────
void oledCountdownScreen(int secsLeft) {
  oled.clearDisplay();

  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);

  // Summary line
  oled.setCursor(0, 0);
  oled.printf("Emotion: %s", EMOTION_NAMES[g_dominantEmotion]);
  oled.setCursor(0, 10);
  oled.printf("Risk: %.0f/100 [%s]", g_riskScore, RISK_LABELS[g_riskLevel]);

  // Divider
  oled.drawLine(0, 20, 127, 20, SSD1306_WHITE);

  // Big countdown number
  oled.setTextSize(3);
  int cx = (secsLeft >= 10) ? 44 : 52;
  oled.setCursor(cx, 26);
  oled.print(secsLeft);
  oled.setTextSize(1);
  oled.setCursor(0, 56);
  oled.print(F("Next cycle in..."));

  // Progress bar (depleting)
  int barW = constrain((int)((float)secsLeft / COUNTDOWN_SECS * 126), 0, 126);
  oled.drawRect(0, 47, 128, 7, SSD1306_WHITE);
  oled.fillRect(1, 48, barW, 5, SSD1306_WHITE);

  oled.display();
}

// =============================================================================
//  Web Server HTML
// =============================================================================
static const char HTML_PAGE[] PROGMEM = R"rawhtml(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CogEdge Dashboard</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',sans-serif;padding:12px}
  h1{text-align:center;font-size:1.4em;color:#58a6ff;margin-bottom:12px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
  .card h2{font-size:.85em;color:#8b949e;text-transform:uppercase;margin-bottom:8px}
  .feat-row{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #21262d;font-size:.9em}
  .feat-val{color:#58a6ff;font-weight:600}
  .gauge-outer{background:#21262d;border-radius:20px;height:22px;overflow:hidden;margin:6px 0}
  .gauge-fill{height:100%;border-radius:20px;transition:width .4s,background .4s}
  .risk-label{text-align:center;font-size:1.6em;font-weight:700;margin-top:4px}
  .risk-score{text-align:center;font-size:.85em;color:#8b949e}
  .emo-row{display:flex;align-items:center;gap:6px;margin:4px 0;font-size:.82em}
  .emo-name{width:70px}
  .emo-bar-bg{flex:1;background:#21262d;border-radius:4px;height:10px;overflow:hidden}
  .emo-bar{height:100%;border-radius:4px;transition:width .4s}
  .emo-pct{width:38px;text-align:right;color:#8b949e}
  .mfcc-grid{display:grid;grid-template-columns:repeat(13,1fr);gap:3px;margin-top:6px}
  .mfcc-cell{border-radius:4px;padding:4px 2px;text-align:center;font-size:.7em;color:#fff;font-weight:600}
  .status{text-align:center;font-size:.75em;color:#8b949e;margin-top:10px}
  .cycle-badge{display:inline-block;background:#1f6feb;color:#fff;padding:2px 10px;border-radius:20px;font-size:.8em;font-weight:700}
  .phase-badge{display:inline-block;padding:2px 10px;border-radius:20px;font-size:.8em;font-weight:700;margin-left:6px}
</style>
</head>
<body>
<h1>&#x26A1; CogEdge &mdash; Live Mental Health Monitor</h1>
<p style="text-align:center;margin-bottom:10px">
  <span class="cycle-badge" id="cycBadge">Cycle #1</span>
  <span class="phase-badge" id="phaseBadge" style="background:#1f6feb">WAITING</span>
</p>
<div class="grid">
  <div class="card">
    <h2>DSP Features</h2>
    <div class="feat-row"><span>F0 (Pitch)</span><span class="feat-val"><span id="f0">—</span> Hz</span></div>
    <div class="feat-row"><span>RMS Energy</span><span class="feat-val"><span id="rms">—</span> dB</span></div>
    <div class="feat-row"><span>Zero Crossing Rate</span><span class="feat-val"><span id="zcr">—</span></span></div>
    <div class="feat-row"><span>Jitter</span><span class="feat-val"><span id="jitter">—</span> %</span></div>
    <div class="feat-row"><span>Shimmer</span><span class="feat-val"><span id="shimmer">—</span> %</span></div>
    <div class="feat-row"><span>HNR</span><span class="feat-val"><span id="hnr">—</span> dB</span></div>
    <div class="feat-row"><span>Spectral Centroid</span><span class="feat-val"><span id="cent">—</span> Hz</span></div>
  </div>
  <div class="card">
    <h2>Mental Health Risk</h2>
    <div class="gauge-outer"><div class="gauge-fill" id="gauge" style="width:0%"></div></div>
    <div class="risk-score">Score: <span id="rscore">0</span> / 100</div>
    <div class="risk-label" id="rlabel">—</div>
  </div>
  <div class="card">
    <h2>Emotion Probabilities</h2>
    <div id="emoBars"></div>
  </div>
  <div class="card">
    <h2>MFCC Coefficients (c1–c13)</h2>
    <div class="mfcc-grid" id="mfccGrid"></div>
  </div>
</div>
<div class="status" id="status">Connecting...</div>
<script>
const EMO_NAMES  = ["Neutral","Calm","Anxious","Stressed","Depressed","Agitated"];
const EMO_COLORS = ["#3fb950","#58a6ff","#f0883e","#ff7b72","#8b949e","#d2a8ff"];
const PHASE_COLORS = {"SPEAK":"#3fb950","PROCESS":"#f0883e","RESULT":"#58a6ff","COUNTDOWN":"#d2a8ff","READY":"#8b949e"};
const emoBarsDiv = document.getElementById("emoBars");
EMO_NAMES.forEach((name,i)=>{
  emoBarsDiv.innerHTML += `<div class="emo-row">
    <span class="emo-name">${name}</span>
    <div class="emo-bar-bg"><div class="emo-bar" id="ebar${i}" style="width:0%;background:${EMO_COLORS[i]}"></div></div>
    <span class="emo-pct" id="epct${i}">0%</span></div>`;
});
const mfccGrid = document.getElementById("mfccGrid");
for(let n=0;n<13;n++) mfccGrid.innerHTML += `<div class="mfcc-cell" id="mc${n}" style="background:#21262d">c${n+1}<br><span id="mv${n}">0</span></div>`;
function riskColor(l){ return l===0?"#3fb950":l===1?"#d29922":"#f85149"; }
async function fetchData(){
  try{
    const r = await fetch("/api/data");
    const d = await r.json();
    document.getElementById("f0").textContent      = d.f0.toFixed(1);
    document.getElementById("rms").textContent     = d.rms.toFixed(1);
    document.getElementById("zcr").textContent     = d.zcr.toFixed(1);
    document.getElementById("jitter").textContent  = d.jitter.toFixed(2);
    document.getElementById("shimmer").textContent = d.shimmer.toFixed(2);
    document.getElementById("hnr").textContent     = d.hnr.toFixed(1);
    document.getElementById("cent").textContent    = d.spectCent.toFixed(0);
    const col = riskColor(d.riskLevel);
    document.getElementById("gauge").style.width      = d.riskScore.toFixed(0)+"%";
    document.getElementById("gauge").style.background = col;
    document.getElementById("rscore").textContent     = d.riskScore.toFixed(1);
    document.getElementById("rlabel").textContent     = d.riskLabel;
    document.getElementById("rlabel").style.color     = col;
    d.emotionScores.forEach((p,i)=>{
      const pct=(p*100).toFixed(0);
      document.getElementById("ebar"+i).style.width=pct+"%";
      document.getElementById("epct"+i).textContent=pct+"%";
    });
    d.mfcc.forEach((v,i)=>{
      const cell=document.getElementById("mc"+i);
      document.getElementById("mv"+i).textContent=v.toFixed(1);
      if(v>0) cell.style.background=`rgba(63,185,80,${Math.min(v/10,1)*0.8+0.2})`;
      else if(v<0) cell.style.background=`rgba(248,81,73,${Math.min(-v/10,1)*0.8+0.2})`;
      else cell.style.background="#21262d";
    });
    document.getElementById("cycBadge").textContent   = "Cycle #"+d.cycle;
    const pb = document.getElementById("phaseBadge");
    pb.textContent = d.phase;
    pb.style.background = PHASE_COLORS[d.phase]||"#8b949e";
    document.getElementById("status").textContent =
      `ESP32 IP: ${d.ip}  |  Uptime: ${d.uptime}s  |  Last update: ${new Date().toLocaleTimeString()}`;
  } catch(e){
    document.getElementById("status").textContent="Waiting for data... ("+e.message+")";
  }
}
fetchData();
setInterval(fetchData,1000);
</script>
</body>
</html>
)rawhtml";

// =============================================================================
//  buildJSONResponse()
// =============================================================================
String g_currentPhase = "READY";

String buildJSONResponse() {
  String json = "{";
  json += "\"f0\":"        + String(g_f0, 1)        + ",";
  json += "\"rms\":"       + String(g_rms, 1)       + ",";
  json += "\"zcr\":"       + String(g_zcr, 1)       + ",";
  json += "\"jitter\":"    + String(g_jitter, 2)    + ",";
  json += "\"shimmer\":"   + String(g_shimmer, 2)   + ",";
  json += "\"hnr\":"       + String(g_hnr, 1)       + ",";
  json += "\"spectCent\":" + String(g_spectCent, 0) + ",";
  json += "\"dominantEmotion\":\"" + String(EMOTION_NAMES[g_dominantEmotion]) + "\",";
  json += "\"emotionScores\":[";
  for (int i = 0; i < 6; i++) { json += String(g_emotionScores[i], 3); if (i < 5) json += ","; }
  json += "],\"mfcc\":[";
  for (int i = 0; i < NUM_MFCC; i++) { json += String(g_mfcc[i], 2); if (i < NUM_MFCC - 1) json += ","; }
  json += "],";
  json += "\"riskScore\":"  + String(g_riskScore, 1) + ",";
  json += "\"riskLevel\":"  + String(g_riskLevel)    + ",";
  json += "\"riskLabel\":\"" + String(RISK_LABELS[g_riskLevel]) + "\",";
  json += "\"cycle\":"      + String(g_cycleCount)   + ",";
  json += "\"phase\":\""    + g_currentPhase         + "\",";
  json += "\"uptime\":"     + String(millis() / 1000UL) + ",";
  json += "\"ip\":\""       + WiFi.localIP().toString() + "\"";
  json += "}";
  return json;
}

// =============================================================================
//  setupWebServer()
// =============================================================================
void setupWebServer() {
  server.on("/", HTTP_GET, []() {
    server.sendHeader("Cache-Control", "no-cache");
    server.send_P(200, "text/html", HTML_PAGE);
  });
  server.on("/api/data", HTTP_GET, []() {
    server.sendHeader("Access-Control-Allow-Origin", "*");
    server.sendHeader("Cache-Control", "no-cache");
    server.send(200, "application/json", buildJSONResponse());
  });
  server.on("/api/health", HTTP_GET, []() {
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });
  server.onNotFound([]() { server.send(404, "text/plain", "Not Found"); });
  server.begin();
  Serial.println(F("[HTTP] Web server started on port 80"));
}

// =============================================================================
//  bootAnimation()
// =============================================================================
void bootAnimation() {
  oled.clearDisplay();
  oled.setTextSize(2);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(10, 6);
  oled.print(F("CogEdge"));
  oled.setTextSize(1);
  oled.setCursor(0, 30);
  oled.print(F("Speech Emotion System"));
  oled.setCursor(0, 42);
  oled.print(F("  ECE Final Year 2025"));
  oled.setCursor(30, 55);
  oled.print(F("Booting..."));
  oled.display();

  int leds[] = { LED_GREEN, LED_YELLOW, LED_RED };
  for (int i = 0; i < 3; i++) {
    digitalWrite(leds[i], HIGH); delay(180);
    digitalWrite(leds[i], LOW);  delay(80);
  }
  buzzerBeep(1, 80, 0);
}

// =============================================================================
//  setup()
// =============================================================================
void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println(F("\n===== CogEdge Advanced — Booting ====="));

  pinMode(LED_GREEN,  OUTPUT); pinMode(LED_YELLOW, OUTPUT);
  pinMode(LED_RED,    OUTPUT); pinMode(BUZZER_PIN, OUTPUT);
  ledsOff(); digitalWrite(BUZZER_PIN, LOW);

  Wire.begin();
  if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR))
    Serial.println(F("[ERR] OLED not found!"));
  else
    Serial.println(F("[OK] OLED initialized"));
  oled.setTextWrap(false);

  bootAnimation();
  initI2S();
  buildMelFilterbank();

  for (int i = 0; i < NUM_MFCC; i++) g_mfcc[i] = 0.0f;
  for (int i = 0; i < 6; i++) g_emotionScores[i] = 1.0f / 6.0f;

  // ── WiFi ──────────────────────────────────────────────────────────────────
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setCursor(0, 18);
  oled.printf("WiFi: %s", WIFI_SSID);
  oled.setCursor(0, 30);
  oled.print(F("Connecting..."));
  oled.display();

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print(F("[WiFi] Connecting"));
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 40) {
    delay(500); Serial.print("."); attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WiFi] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
    oled.clearDisplay();
    oled.setCursor(0, 10); oled.print(F("WiFi Connected!"));
    oled.setCursor(0, 24); oled.print(F("IP:"));
    oled.setCursor(0, 34); oled.print(WiFi.localIP().toString());
    oled.setCursor(0, 50); oled.print(F("Starting server..."));
    oled.display(); delay(1500);
    setupWebServer();
  } else {
    Serial.println(F("\n[WARN] WiFi failed — offline mode"));
    oled.clearDisplay();
    oled.setCursor(0, 24); oled.print(F("WiFi FAILED"));
    oled.setCursor(0, 36); oled.print(F("Offline mode"));
    oled.display(); delay(1500);
  }

  Serial.println(F("===== System Ready =====\n"));
  buzzerBeep(2, 100, 100);
}

// =============================================================================
//  loop()  —  STATE MACHINE
//
//  STATE_SPEAK      → Show mic prompt, record SPEAK_DURATION_MS of audio
//  STATE_PROCESS    → FFT / MFCC / Classify / Risk
//  STATE_RESULT     → Show result on OLED + LED + buzzer, hold RESULT_HOLD_MS
//  STATE_COUNTDOWN  → 10-second countdown, then back to SPEAK
// =============================================================================
SystemState  state         = STATE_SPEAK;
unsigned long stateEnter   = 0;   // millis() when current state was entered

void loop() {
  server.handleClient();
  unsigned long now = millis();

  switch (state) {

    // ── SPEAK ────────────────────────────────────────────────────────────────
    case STATE_SPEAK: {
      if (stateEnter == 0) {
        stateEnter = now;
        g_currentPhase = "SPEAK";
        ledsOff();
        digitalWrite(LED_GREEN, HIGH);   // Green = ready to record
        buzzerBeep(1, 120, 0);           // Single beep = start speaking
        Serial.printf("\n===== CYCLE %d — SPEAK =====\n", g_cycleCount + 1);
      }

      unsigned long elapsed = now - stateEnter;
      oledSpeakScreen(elapsed);

      // Flash green LED as recording indicator
      digitalWrite(LED_GREEN, (now / 300) % 2 ? HIGH : LOW);

      if (elapsed >= SPEAK_DURATION_MS) {
        // Transition to PROCESS
        digitalWrite(LED_GREEN, LOW);
        buzzerBeep(1, 60, 0);            // Short beep = recording done
        state = STATE_PROCESS;
        stateEnter = 0;
      }
      break;
    }

    // ── PROCESS ──────────────────────────────────────────────────────────────
    case STATE_PROCESS: {
      if (stateEnter == 0) {
        stateEnter = now;
        g_currentPhase = "PROCESS";
        ledsOff();
        // Blink yellow while processing
        digitalWrite(LED_YELLOW, HIGH);
        Serial.println(F("[PROCESS] Running DSP pipeline..."));
      }

      // Step 1: Capture
      oledProcessingScreen("Capturing audio...");
      if (!captureAudio()) {
        // Audio failed — skip to result with defaults
        state = STATE_RESULT;
        stateEnter = 0;
        break;
      }

      // Step 2: Features
      oledProcessingScreen("Extracting features...");
      extractFeatures();

      // Step 3: MFCC
      oledProcessingScreen("Computing MFCC...");
      computeMFCC();

      // Step 4: Classify
      oledProcessingScreen("Classifying emotion...");
      classifyEmotion();

      // Step 5: Risk
      oledProcessingScreen("Predicting risk...");
      predictRisk();

      g_dataReady = true;
      state = STATE_RESULT;
      stateEnter = 0;
      break;
    }

    // ── RESULT ───────────────────────────────────────────────────────────────
    case STATE_RESULT: {
      if (stateEnter == 0) {
        stateEnter = now;
        g_currentPhase = "RESULT";

        // Set LED to risk level
        setLED(g_riskLevel);

        // Buzzer alert
        if (g_riskLevel == 2) {
          buzzerBeep(3, 200, 150);       // 3 loud beeps = HIGH risk
        } else if (g_riskLevel == 1) {
          buzzerBeep(2, 120, 100);       // 2 medium = MODERATE
        } else {
          buzzerBeep(1, 100, 0);         // 1 soft = LOW
        }

        Serial.printf("[RESULT] Emotion: %s | Risk: %.1f (%s)\n",
          EMOTION_NAMES[g_dominantEmotion], g_riskScore, RISK_LABELS[g_riskLevel]);
      }

      oledResultScreen();

      if (now - stateEnter >= RESULT_HOLD_MS) {
        state = STATE_COUNTDOWN;
        stateEnter = 0;
      }
      break;
    }

    // ── COUNTDOWN ────────────────────────────────────────────────────────────
    case STATE_COUNTDOWN: {
      if (stateEnter == 0) {
        stateEnter = now;
        g_currentPhase = "COUNTDOWN";
        ledsOff();
        Serial.printf("[COUNTDOWN] Next cycle in %d seconds...\n", COUNTDOWN_SECS);
      }

      unsigned long elapsed = now - stateEnter;
      int secsLeft = COUNTDOWN_SECS - (int)(elapsed / 1000);
      secsLeft = max(secsLeft, 0);

      oledCountdownScreen(secsLeft);

      // Pulse all LEDs at 1Hz during countdown
      int ledOn = (now / 500) % 2;
      if (!ledOn) { ledsOff(); }
      else {
        if (g_riskLevel == 0) digitalWrite(LED_GREEN,  HIGH);
        else if (g_riskLevel == 1) digitalWrite(LED_YELLOW, HIGH);
        else digitalWrite(LED_RED, HIGH);
      }

      if (elapsed >= (unsigned long)(COUNTDOWN_SECS * 1000)) {
        // Restart cycle
        g_cycleCount++;
        ledsOff();
        buzzerBeep(2, 80, 80);           // Double beep = new cycle starting
        state = STATE_SPEAK;
        stateEnter = 0;
        Serial.printf("\n===== RESTARTING CYCLE %d =====\n", g_cycleCount + 1);
      }
      break;
    }
  }
}
