/*
 * ============================================================
 *  CogEdge — Cognitive Edge-Based Emotion-Aware Speech Signal Processing
 *  for Real-Time Mental Health Risk Prediction
 *
 *  Hardware : ESP32 DevKit C (ESP32-WROOM-32)
 *  Mic      : INMP441 I2S Digital MEMS Microphone
 *  Display  : SSD1306 OLED 128×64 (I2C @ 0x3C)
 *  LEDs     : Green (GPIO 2) | Yellow (GPIO 4) | Red (GPIO 26)
 *  Buzzer   : Active Buzzer (GPIO 12)
 *
 *  Libraries Required (install via Arduino Library Manager):
 *    - Adafruit SSD1306
 *    - Adafruit GFX Library
 *    - arduinoFFT  (by Enrique Condes)
 *    - WebServer   (built-in with ESP32 core)
 *    - WiFi        (built-in with ESP32 core)
 *    - driver/i2s  (built-in with ESP32 core)
 *
 *  ESP32 Board URL (File → Preferences):
 *    https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
 *
 *  Board: "ESP32 Dev Module"  |  Upload Speed: 921600  |  Flash: 4MB
 * ============================================================
 */

// ─── WIFI CREDENTIALS ────────────────────────────────────────────────────────
// ⚠ EDIT THESE before uploading!
const char* WIFI_SSID     = "YOUR_WIFI_SSID";       // Replace with your WiFi name
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";   // Replace with your WiFi password
// ─────────────────────────────────────────────────────────────────────────────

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
#define SAMPLE_RATE       16000    // Audio samples per second (16 kHz)
#define SAMPLES           1024     // FFT size — must be power of 2
#define NUM_MFCC          13       // MFCC coefficients to keep
#define NUM_MEL_FILTERS   26       // Mel filterbank channels
#define MEL_LOW_FREQ      80.0f    // Mel filterbank lower bound (Hz)
#define MEL_HIGH_FREQ     8000.0f  // Mel filterbank upper bound (Hz)
#define ANALYSIS_INTERVAL 4000     // Analysis cycle (ms)

// ─── I2S PIN DEFINITIONS ──────────────────────────────────────────────────────
#define I2S_PORT    I2S_NUM_0
#define I2S_SCK_PIN 14             // Bit Clock  → INMP441 SCK
#define I2S_WS_PIN  27             // Word Select → INMP441 WS
#define I2S_SD_PIN  25             // Serial Data → INMP441 SD

// ─── GPIO PIN DEFINITIONS ─────────────────────────────────────────────────────
#define LED_GREEN    2
#define LED_YELLOW   4
#define LED_RED      26
#define BUZZER_PIN   12

// ─── OLED CONFIG ──────────────────────────────────────────────────────────────
#define OLED_WIDTH   128
#define OLED_HEIGHT  64
#define OLED_ADDR    0x3C          // Try 0x3D if display is blank
#define OLED_RESET   -1

// ─── GLOBAL OBJECTS ───────────────────────────────────────────────────────────
Adafruit_SSD1306 oled(OLED_WIDTH, OLED_HEIGHT, &Wire, OLED_RESET);
WebServer        server(80);

// ─── FFT BUFFERS ──────────────────────────────────────────────────────────────
double vReal[SAMPLES];
double vImag[SAMPLES];
ArduinoFFT<double> FFT = ArduinoFFT<double>(vReal, vImag, SAMPLES, SAMPLE_RATE);

// ─── MEL FILTERBANK ───────────────────────────────────────────────────────────
// Precomputed once at boot: melFilterbank[filter][bin]
float melFilterbank[NUM_MEL_FILTERS][SAMPLES / 2 + 1];

// ─── SHARED RESULT VARIABLES ──────────────────────────────────────────────────
// These are updated every ANALYSIS_INTERVAL and read by the web server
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
volatile int    g_dominantEmotion = 0;   // index into EMOTION_NAMES[]
volatile float  g_riskScore   = 0.0f;
volatile int    g_riskLevel   = 0;       // 0=LOW 1=MODERATE 2=HIGH
volatile bool   g_dataReady   = false;
volatile unsigned long g_uptime = 0;

const char* EMOTION_NAMES[] = { "Neutral", "Calm", "Anxious", "Stressed", "Depressed", "Agitated" };
const char* RISK_LABELS[]   = { "LOW", "MODERATE", "HIGH" };

// ─── HELPER: Hz → Mel ─────────────────────────────────────────────────────────
static inline float hzToMel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

// ─── HELPER: Mel → Hz ─────────────────────────────────────────────────────────
static inline float melToHz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

// =============================================================================
//  buildMelFilterbank()
//  Called ONCE in setup(). Computes 26 triangular Mel-scale filters.
// =============================================================================
void buildMelFilterbank() {
    int   numBins  = SAMPLES / 2 + 1;          // 513 frequency bins
    float melLow   = hzToMel(MEL_LOW_FREQ);
    float melHigh  = hzToMel(MEL_HIGH_FREQ);

    // Evenly spaced Mel centre points (NUM_MEL_FILTERS + 2 points)
    float melPoints[NUM_MEL_FILTERS + 2];
    for (int m = 0; m < NUM_MEL_FILTERS + 2; m++) {
        melPoints[m] = melLow + m * (melHigh - melLow) / (NUM_MEL_FILTERS + 1);
    }

    // Convert Mel points to FFT bin indices
    int binPoints[NUM_MEL_FILTERS + 2];
    for (int m = 0; m < NUM_MEL_FILTERS + 2; m++) {
        float hz = melToHz(melPoints[m]);
        binPoints[m] = (int)roundf(hz * (float)SAMPLES / (float)SAMPLE_RATE);
        binPoints[m] = constrain(binPoints[m], 0, numBins - 1);
    }

    // Build triangular filters
    memset(melFilterbank, 0, sizeof(melFilterbank));
    for (int m = 0; m < NUM_MEL_FILTERS; m++) {
        int lo  = binPoints[m];
        int ctr = binPoints[m + 1];
        int hi  = binPoints[m + 2];

        for (int k = lo; k <= ctr; k++) {
            if (ctr != lo)
                melFilterbank[m][k] = (float)(k - lo) / (float)(ctr - lo);
        }
        for (int k = ctr; k <= hi; k++) {
            if (hi != ctr)
                melFilterbank[m][k] = (float)(hi - k) / (float)(hi - ctr);
        }
    }

    Serial.println(F("[OK] Mel filterbank built (26 filters)"));
}

// =============================================================================
//  initI2S()
//  Configures ESP32 I2S peripheral for INMP441 microphone input.
// =============================================================================
void initI2S() {
    i2s_config_t cfg = {
        .mode                 = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate          = SAMPLE_RATE,
        .bits_per_sample      = I2S_BITS_PER_SAMPLE_32BIT, // 24-bit data in upper bits
        .channel_format       = I2S_CHANNEL_FMT_ONLY_LEFT, // L/R=GND → left channel
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags     = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count        = 8,                         // 8 DMA buffers (ring)
        .dma_buf_len          = 64,                        // 64 samples per buffer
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

    if (i2s_driver_install(I2S_PORT, &cfg, 0, NULL) != ESP_OK) {
        Serial.println(F("[ERR] I2S driver install failed!"));
        return;
    }
    if (i2s_set_pin(I2S_PORT, &pins) != ESP_OK) {
        Serial.println(F("[ERR] I2S pin config failed!"));
        return;
    }
    i2s_zero_dma_buffer(I2S_PORT);
    Serial.println(F("[OK] I2S initialized @ 16kHz, 32-bit"));
}

// =============================================================================
//  captureAudio()
//  Reads SAMPLES (1024) samples from I2S DMA into vReal[], normalised ±1.0.
//  Returns true on success.
// =============================================================================
bool captureAudio() {
    int32_t rawBuf[SAMPLES];
    size_t  bytesRead = 0;

    esp_err_t err = i2s_read(
        I2S_PORT,
        rawBuf,
        sizeof(rawBuf),
        &bytesRead,
        pdMS_TO_TICKS(1000)
    );

    if (err != ESP_OK || bytesRead == 0) {
        Serial.println(F("[ERR] I2S read failed"));
        return false;
    }

    int samplesRead = bytesRead / sizeof(int32_t);

    // INMP441 outputs 24-bit in the top 24 bits of a 32-bit word.
    // Shift right 8 to get signed 24-bit, then normalise to ±1.0.
    for (int i = 0; i < samplesRead; i++) {
        vReal[i] = (double)(rawBuf[i] >> 8) / (double)0x7FFFFF;
        vImag[i] = 0.0;
    }
    // Zero-pad if fewer samples returned
    for (int i = samplesRead; i < SAMPLES; i++) {
        vReal[i] = 0.0;
        vImag[i] = 0.0;
    }

    Serial.printf("[I2S] Captured %d samples\n", samplesRead);
    return true;
}

// =============================================================================
//  extractFeatures()
//  Computes RMS, ZCR, Hamming window, FFT, F0, Spectral Centroid,
//  Jitter, Shimmer, HNR from vReal[].
// =============================================================================
void extractFeatures() {
    // --- RMS Energy ---
    double sumSq = 0.0;
    for (int i = 0; i < SAMPLES; i++) sumSq += vReal[i] * vReal[i];
    double rmsLin = sqrt(sumSq / SAMPLES);
    g_rms = (rmsLin > 1e-10) ? (float)(20.0 * log10(rmsLin)) : -60.0f;

    // --- Zero Crossing Rate ---
    int zcCount = 0;
    for (int i = 1; i < SAMPLES; i++) {
        if ((vReal[i] >= 0.0 && vReal[i - 1] < 0.0) ||
            (vReal[i] <  0.0 && vReal[i - 1] >= 0.0)) {
            zcCount++;
        }
    }
    g_zcr = (float)zcCount * ((float)SAMPLE_RATE / (float)SAMPLES);

    // --- Hamming Window ---
    for (int i = 0; i < SAMPLES; i++) {
        double w = 0.54 - 0.46 * cos(2.0 * PI * i / (SAMPLES - 1));
        vReal[i] *= w;
    }

    // --- FFT (Cooley-Tukey in-place) ---
    FFT.compute(FFTDirection::Forward);
    FFT.complexToMagnitude();
    // vReal[0..SAMPLES/2] now holds magnitude spectrum

    // --- Fundamental Frequency (F0) ---
    // Search bins 5 (≈80Hz) to 32 (≈500Hz) for peak
    double maxMag   = 0.0;
    int    peakBin  = 5;
    for (int k = 5; k <= 32; k++) {
        if (vReal[k] > maxMag) {
            maxMag  = vReal[k];
            peakBin = k;
        }
    }
    g_f0 = (maxMag > 0.001) ? (float)peakBin * (float)SAMPLE_RATE / (float)SAMPLES : 0.0f;

    // --- Spectral Centroid ---
    double sumMag     = 0.0;
    double sumMagFreq = 0.0;
    for (int k = 1; k < SAMPLES / 2; k++) {
        double freq = (double)k * SAMPLE_RATE / SAMPLES;
        sumMag     += vReal[k];
        sumMagFreq += freq * vReal[k];
    }
    g_spectCent = (sumMag > 1e-10) ? (float)(sumMagFreq / sumMag) : 1000.0f;

    // --- Jitter (cycle-to-cycle F0 perturbation, simplified) ---
    // Collect period-to-period variation in peak region
    float periods[8];
    int   pCount = 0;
    for (int k = max(2, peakBin - 3); k <= min((int)(SAMPLES / 2) - 2, peakBin + 3) && pCount < 8; k++) {
        if (vReal[k] > 0.0001f)
            periods[pCount++] = 1.0f / ((float)k * SAMPLE_RATE / SAMPLES);
    }
    if (pCount >= 2) {
        float meanPeriod = 0.0f;
        for (int i = 0; i < pCount; i++) meanPeriod += periods[i];
        meanPeriod /= pCount;

        float jitterSum = 0.0f;
        for (int i = 0; i < pCount; i++) jitterSum += fabsf(periods[i] - meanPeriod);
        g_jitter = (g_f0 > 1.0f) ? (jitterSum / pCount) / meanPeriod * 100.0f : 0.0f;
    } else {
        g_jitter = 0.0f;
    }

    // --- Shimmer (amplitude perturbation, simplified) ---
    // Use magnitude variation around the fundamental bin
    float ampVals[5];
    int   aCount = 0;
    for (int k = max(1, peakBin - 2); k <= min((int)(SAMPLES / 2) - 1, peakBin + 2) && aCount < 5; k++) {
        ampVals[aCount++] = (float)vReal[k];
    }
    if (aCount >= 2) {
        float meanAmp = 0.0f;
        for (int i = 0; i < aCount; i++) meanAmp += ampVals[i];
        meanAmp /= aCount;
        float shimSum = 0.0f;
        for (int i = 0; i < aCount; i++) shimSum += fabsf(ampVals[i] - meanAmp);
        g_shimmer = (meanAmp > 1e-6) ? (shimSum / aCount) / meanAmp * 100.0f : 0.0f;
    } else {
        g_shimmer = 0.0f;
    }

    // --- HNR (Harmonic-to-Noise Ratio) ---
    // Harmonic power = energy at F0 bin and 2nd harmonic
    // Noise power = total energy minus harmonic energy
    double harmPow = 0.0;
    int    h2bin   = peakBin * 2;
    harmPow += vReal[peakBin] * vReal[peakBin];
    if (h2bin < SAMPLES / 2) harmPow += vReal[h2bin] * vReal[h2bin];

    double totalPow = 0.0;
    for (int k = 1; k < SAMPLES / 2; k++) totalPow += vReal[k] * vReal[k];

    double noisePow = totalPow - harmPow;
    if (noisePow < 1e-10) noisePow = 1e-10;
    g_hnr = (harmPow > 1e-10) ? (float)(10.0 * log10(harmPow / noisePow)) : 0.0f;
    g_hnr = constrain(g_hnr, -10.0f, 35.0f);

    // --- Pitch Variability (used in risk formula) ---
    g_pitchVar = g_jitter;   // Proxy: high jitter = high pitch variability

    Serial.printf("[FEAT] F0=%.1fHz RMS=%.1fdB ZCR=%.1f Jitter=%.2f%% HNR=%.1fdB\n",
                  g_f0, g_rms, g_zcr, g_jitter, g_hnr);
}

// =============================================================================
//  computeMFCC()
//  Applies mel filterbank → log compression → DCT-II → 13 coefficients.
// =============================================================================
void computeMFCC() {
    // Step 1: Apply filterbank to FFT magnitude spectrum
    float melEnergies[NUM_MEL_FILTERS];
    for (int m = 0; m < NUM_MEL_FILTERS; m++) {
        float energy = 0.0f;
        for (int k = 0; k <= SAMPLES / 2; k++) {
            energy += melFilterbank[m][k] * (float)vReal[k];
        }
        // Step 2: Log compression (natural log, epsilon prevents log(0))
        melEnergies[m] = logf(energy + 1e-6f);
    }

    // Step 3: DCT-II to decorrelate, keep first NUM_MFCC coefficients
    float norm = sqrtf(2.0f / (float)NUM_MEL_FILTERS);
    for (int n = 0; n < NUM_MFCC; n++) {
        float sum = 0.0f;
        for (int m = 0; m < NUM_MEL_FILTERS; m++) {
            sum += melEnergies[m] * cosf(PI * n * (2.0f * m + 1.0f) / (2.0f * NUM_MEL_FILTERS));
        }
        g_mfcc[n] = norm * sum;
    }

    Serial.printf("[MFCC] c1=%.2f c2=%.2f c3=%.2f c4=%.2f c5=%.2f ...\n",
                  g_mfcc[0], g_mfcc[1], g_mfcc[2], g_mfcc[3], g_mfcc[4]);
}

// =============================================================================
//  classifyEmotion()
//  Rule-based weighted scoring for 6 emotion classes + softmax normalisation.
//  Emotion indices: 0=Neutral 1=Calm 2=Anxious 3=Stressed 4=Depressed 5=Agitated
// =============================================================================
void classifyEmotion() {
    float scores[6] = {0.0f};

    // Normalise features to rough [0,1] ranges for scoring
    float f0Norm    = constrain((g_f0 - 80.0f) / 220.0f, 0.0f, 1.0f);   // 80–300Hz
    float rmsNorm   = constrain((g_rms + 30.0f) / 20.0f, 0.0f, 1.0f);   // -30 to -10dB
    float zcrNorm   = constrain(g_zcr / 300.0f, 0.0f, 1.0f);
    float jitNorm   = constrain(g_jitter / 5.0f, 0.0f, 1.0f);
    float hnrNorm   = constrain((g_hnr - 5.0f) / 25.0f, 0.0f, 1.0f);    // 5–30dB
    float centNorm  = constrain((g_spectCent - 500.0f) / 2500.0f, 0.0f, 1.0f);

    // 0 - Neutral: moderate energy, moderate F0, low jitter
    scores[0] = 0.5f * (1.0f - fabsf(rmsNorm - 0.5f))
              + 0.3f * (1.0f - fabsf(f0Norm   - 0.5f))
              + 0.2f * (1.0f - jitNorm);

    // 1 - Calm: low ZCR, good HNR, low jitter, moderate energy
    scores[1] = 0.4f * hnrNorm
              + 0.3f * (1.0f - zcrNorm)
              + 0.2f * (1.0f - jitNorm)
              + 0.1f * (1.0f - fabsf(rmsNorm - 0.4f));

    // 2 - Anxious: elevated F0, high ZCR, moderate jitter
    scores[2] = 0.35f * f0Norm
              + 0.30f * zcrNorm
              + 0.20f * jitNorm
              + 0.15f * centNorm;

    // 3 - Stressed: high jitter, high shimmer, high ZCR, elevated F0
    float shimNorm = constrain(g_shimmer / 6.0f, 0.0f, 1.0f);
    scores[3] = 0.30f * jitNorm
              + 0.25f * shimNorm
              + 0.25f * zcrNorm
              + 0.20f * f0Norm;

    // 4 - Depressed: low energy, low F0, low HNR, low ZCR
    scores[4] = 0.35f * (1.0f - rmsNorm)
              + 0.30f * (1.0f - f0Norm)
              + 0.20f * (1.0f - hnrNorm)
              + 0.15f * (1.0f - zcrNorm);

    // 5 - Agitated: very high ZCR, very high F0, high shimmer
    scores[5] = 0.40f * zcrNorm
              + 0.30f * f0Norm
              + 0.30f * shimNorm;

    // Softmax normalisation
    float maxScore = scores[0];
    for (int i = 1; i < 6; i++) if (scores[i] > maxScore) maxScore = scores[i];

    float expSum = 0.0f;
    float expScores[6];
    for (int i = 0; i < 6; i++) {
        expScores[i] = expf(scores[i] - maxScore);   // subtract max for stability
        expSum += expScores[i];
    }

    int dominant = 0;
    for (int i = 0; i < 6; i++) {
        g_emotionScores[i] = expScores[i] / expSum;
        if (g_emotionScores[i] > g_emotionScores[dominant]) dominant = i;
    }
    g_dominantEmotion = dominant;

    Serial.printf("[EMO] Dominant=%s (%.1f%%)\n",
                  EMOTION_NAMES[g_dominantEmotion],
                  g_emotionScores[g_dominantEmotion] * 100.0f);
}

// =============================================================================
//  predictRisk()
//  Weighted biomarker formula → risk score 0–100 → risk level (0/1/2).
//
//  Risk = 0.25×Jitter_norm + 0.20×Shimmer_norm + 0.15×(1-HNR_norm)
//       + 0.15×PitchVar_norm + 0.15×P(Stressed) + 0.10×P(Depressed)
// =============================================================================
void predictRisk() {
    float jitNorm   = constrain(g_jitter / 5.0f, 0.0f, 1.0f);
    float shimNorm  = constrain(g_shimmer / 6.0f, 0.0f, 1.0f);
    float hnrNorm   = constrain((g_hnr - 5.0f) / 25.0f, 0.0f, 1.0f);
    float pitchVNorm= constrain(g_pitchVar / 5.0f, 0.0f, 1.0f);

    float risk =  0.25f * jitNorm
                + 0.20f * shimNorm
                + 0.15f * (1.0f - hnrNorm)
                + 0.15f * pitchVNorm
                + 0.15f * g_emotionScores[3]   // P(Stressed)
                + 0.10f * g_emotionScores[4];  // P(Depressed)

    g_riskScore = constrain(risk, 0.0f, 1.0f) * 100.0f;

    if (g_riskScore < 35.0f)       g_riskLevel = 0;   // LOW
    else if (g_riskScore < 65.0f)  g_riskLevel = 1;   // MODERATE
    else                           g_riskLevel = 2;   // HIGH

    Serial.printf("[RISK] Score=%.1f Level=%s\n", g_riskScore, RISK_LABELS[g_riskLevel]);
}

// =============================================================================
//  updateOLED()
//  128×64 layout:
//    Row 0  (y=0)  : "CogEdge" title  |  emotion
//    Row 1  (y=16) : F0 and Jitter
//    Row 2  (y=26) : HNR
//    Row 3  (y=36) : Risk score + level label
//    Row 4  (y=48) : Progress bar (risk gauge)
// =============================================================================
void updateOLED() {
    oled.clearDisplay();
    oled.setTextSize(1);
    oled.setTextColor(SSD1306_WHITE);

    // Title
    oled.setCursor(0, 0);
    oled.print(F("CogEdge  "));
    oled.print(EMOTION_NAMES[g_dominantEmotion]);

    // Separator line
    oled.drawLine(0, 9, 127, 9, SSD1306_WHITE);

    // Feature values
    oled.setCursor(0, 12);
    oled.printf("F0:%.0fHz  Jit:%.1f%%", g_f0, g_jitter);

    oled.setCursor(0, 22);
    oled.printf("HNR:%.1fdB", g_hnr);

    // Risk score
    oled.setCursor(0, 34);
    const char* riskLabel = RISK_LABELS[g_riskLevel];
    oled.printf("Risk: %.0f  %s", g_riskScore, riskLabel);

    // Progress bar background
    oled.drawRect(0, 46, 128, 10, SSD1306_WHITE);

    // Progress bar fill (risk gauge)
    int barWidth = (int)((g_riskScore / 100.0f) * 126.0f);
    barWidth = constrain(barWidth, 0, 126);
    oled.fillRect(1, 47, barWidth, 8, SSD1306_WHITE);

    oled.display();
}

// =============================================================================
//  updateLEDs()
//  GREEN = LOW risk | YELLOW = MODERATE | RED = HIGH
// =============================================================================
void updateLEDs() {
    digitalWrite(LED_GREEN,  g_riskLevel == 0 ? HIGH : LOW);
    digitalWrite(LED_YELLOW, g_riskLevel == 1 ? HIGH : LOW);
    digitalWrite(LED_RED,    g_riskLevel == 2 ? HIGH : LOW);
}

// =============================================================================
//  triggerAlert()
//  3 short buzzer pulses when risk is HIGH.
// =============================================================================
void triggerAlert() {
    for (int i = 0; i < 3; i++) {
        digitalWrite(BUZZER_PIN, HIGH);
        delay(200);
        digitalWrite(BUZZER_PIN, LOW);
        delay(150);
    }
}

// =============================================================================
//  bootAnimation()
//  LED test sequence + boot screen on OLED.
// =============================================================================
void bootAnimation() {
    // Show boot screen
    oled.clearDisplay();
    oled.setTextSize(2);
    oled.setTextColor(SSD1306_WHITE);
    oled.setCursor(10, 10);
    oled.print(F("CogEdge"));
    oled.setTextSize(1);
    oled.setCursor(0, 38);
    oled.print(F("Emotion-Aware Speech"));
    oled.setCursor(0, 50);
    oled.print(F("  Booting..."));
    oled.display();

    // LED blink sequence: G → Y → R
    int leds[] = { LED_GREEN, LED_YELLOW, LED_RED };
    for (int i = 0; i < 3; i++) {
        digitalWrite(leds[i], HIGH);
        delay(200);
        digitalWrite(leds[i], LOW);
        delay(100);
    }

    // Short boot beep
    digitalWrite(BUZZER_PIN, HIGH);
    delay(80);
    digitalWrite(BUZZER_PIN, LOW);
}

// =============================================================================
//  HTML Dashboard
//  Stored in PROGMEM to use Flash instead of RAM.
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
  /* Risk gauge */
  .gauge-outer{background:#21262d;border-radius:20px;height:22px;overflow:hidden;margin:6px 0}
  .gauge-fill{height:100%;border-radius:20px;transition:width .4s,background .4s}
  .risk-label{text-align:center;font-size:1.6em;font-weight:700;margin-top:4px}
  .risk-score{text-align:center;font-size:.85em;color:#8b949e}
  /* Emotion bars */
  .emo-row{display:flex;align-items:center;gap:6px;margin:4px 0;font-size:.82em}
  .emo-name{width:70px}
  .emo-bar-bg{flex:1;background:#21262d;border-radius:4px;height:10px;overflow:hidden}
  .emo-bar{height:100%;border-radius:4px;transition:width .4s}
  .emo-pct{width:38px;text-align:right;color:#8b949e}
  /* MFCC grid */
  .mfcc-grid{display:grid;grid-template-columns:repeat(13,1fr);gap:3px;margin-top:6px}
  .mfcc-cell{border-radius:4px;padding:4px 2px;text-align:center;font-size:.7em;color:#fff;font-weight:600}
  /* Status bar */
  .status{text-align:center;font-size:.75em;color:#8b949e;margin-top:10px}
  @media(max-width:480px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>&#x26A1; CogEdge — Live Mental Health Monitor</h1>
<div class="grid">
  <!-- DSP Features -->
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
  <!-- Risk Gauge -->
  <div class="card">
    <h2>Mental Health Risk</h2>
    <div class="gauge-outer"><div class="gauge-fill" id="gauge" style="width:0%"></div></div>
    <div class="risk-score">Score: <span id="rscore">0</span> / 100</div>
    <div class="risk-label" id="rlabel">—</div>
  </div>
  <!-- Emotion Bars -->
  <div class="card">
    <h2>Emotion Probabilities</h2>
    <div id="emoBars"></div>
  </div>
  <!-- MFCC -->
  <div class="card">
    <h2>MFCC Coefficients (c1–c13)</h2>
    <div class="mfcc-grid" id="mfccGrid"></div>
  </div>
</div>
<div class="status" id="status">Connecting...</div>

<script>
const EMO_NAMES  = ["Neutral","Calm","Anxious","Stressed","Depressed","Agitated"];
const EMO_COLORS = ["#3fb950","#58a6ff","#f0883e","#ff7b72","#8b949e","#d2a8ff"];

// Build emotion bars once
const emoBarsDiv = document.getElementById("emoBars");
EMO_NAMES.forEach((name,i)=>{
  emoBarsDiv.innerHTML += `
    <div class="emo-row">
      <span class="emo-name">${name}</span>
      <div class="emo-bar-bg"><div class="emo-bar" id="ebar${i}" style="width:0%;background:${EMO_COLORS[i]}"></div></div>
      <span class="emo-pct" id="epct${i}">0%</span>
    </div>`;
});

// Build MFCC grid once
const mfccGrid = document.getElementById("mfccGrid");
for(let n=0;n<13;n++){
  mfccGrid.innerHTML += `<div class="mfcc-cell" id="mc${n}" style="background:#21262d">c${n+1}<br><span id="mv${n}">0</span></div>`;
}

function riskColor(level){
  if(level===0) return "#3fb950";
  if(level===1) return "#d29922";
  return "#f85149";
}

async function fetchData(){
  try{
    const r = await fetch("/api/data");
    const d = await r.json();

    // Features
    document.getElementById("f0").textContent      = d.f0.toFixed(1);
    document.getElementById("rms").textContent     = d.rms.toFixed(1);
    document.getElementById("zcr").textContent     = d.zcr.toFixed(1);
    document.getElementById("jitter").textContent  = d.jitter.toFixed(2);
    document.getElementById("shimmer").textContent = d.shimmer.toFixed(2);
    document.getElementById("hnr").textContent     = d.hnr.toFixed(1);
    document.getElementById("cent").textContent    = d.spectCent.toFixed(0);

    // Risk gauge
    const col = riskColor(d.riskLevel);
    document.getElementById("gauge").style.width      = d.riskScore.toFixed(0)+"%";
    document.getElementById("gauge").style.background = col;
    document.getElementById("rscore").textContent     = d.riskScore.toFixed(1);
    document.getElementById("rlabel").textContent     = d.riskLabel;
    document.getElementById("rlabel").style.color     = col;

    // Emotion bars
    d.emotionScores.forEach((p,i)=>{
      const pct = (p*100).toFixed(0);
      document.getElementById("ebar"+i).style.width = pct+"%";
      document.getElementById("epct"+i).textContent = pct+"%";
    });

    // MFCC cells
    d.mfcc.forEach((v,i)=>{
      const cell  = document.getElementById("mc"+i);
      const span  = document.getElementById("mv"+i);
      span.textContent = v.toFixed(1);
      // Green = positive (harmonic content), Red = negative (noise markers)
      if(v > 0)       cell.style.background = `rgba(63,185,80,${Math.min(v/10,1)*0.8+0.2})`;
      else if(v < 0)  cell.style.background = `rgba(248,81,73,${Math.min(-v/10,1)*0.8+0.2})`;
      else            cell.style.background = "#21262d";
    });

    // Status bar
    const now = new Date();
    document.getElementById("status").textContent =
      `ESP32 IP: ${d.ip}  |  Uptime: ${d.uptime}s  |  Last update: ${now.toLocaleTimeString()}`;

  } catch(e){
    document.getElementById("status").textContent = "Waiting for data... ("+e.message+")";
  }
}

fetchData();
setInterval(fetchData, 3000);
</script>
</body>
</html>
)rawhtml";

// =============================================================================
//  buildJSONResponse()
//  Constructs and returns the JSON API response string.
// =============================================================================
String buildJSONResponse() {
    String ip = WiFi.localIP().toString();

    String json = "{";
    json += "\"f0\":"        + String(g_f0, 1)        + ",";
    json += "\"rms\":"       + String(g_rms, 1)       + ",";
    json += "\"zcr\":"       + String(g_zcr, 1)       + ",";
    json += "\"jitter\":"    + String(g_jitter, 2)    + ",";
    json += "\"shimmer\":"   + String(g_shimmer, 2)   + ",";
    json += "\"hnr\":"       + String(g_hnr, 1)       + ",";
    json += "\"spectCent\":" + String(g_spectCent, 0) + ",";

    // Dominant emotion
    json += "\"dominantEmotion\":\"";
    json += EMOTION_NAMES[g_dominantEmotion];
    json += "\",";

    // Emotion scores array
    json += "\"emotionScores\":[";
    for (int i = 0; i < 6; i++) {
        json += String(g_emotionScores[i], 3);
        if (i < 5) json += ",";
    }
    json += "],";

    // MFCC array
    json += "\"mfcc\":[";
    for (int i = 0; i < NUM_MFCC; i++) {
        json += String(g_mfcc[i], 2);
        if (i < NUM_MFCC - 1) json += ",";
    }
    json += "],";

    json += "\"riskScore\":"  + String(g_riskScore, 1) + ",";
    json += "\"riskLevel\":"  + String(g_riskLevel)    + ",";
    json += "\"riskLabel\":\"" + String(RISK_LABELS[g_riskLevel]) + "\",";
    json += "\"uptime\":"     + String(millis() / 1000UL) + ",";
    json += "\"ip\":\""       + ip + "\"";
    json += "}";

    return json;
}

// =============================================================================
//  setupWebServer()
//  Registers URL routes and starts HTTP server on port 80.
// =============================================================================
void setupWebServer() {
    // GET / → HTML dashboard
    server.on("/", HTTP_GET, []() {
        server.sendHeader("Cache-Control", "no-cache");
        server.send_P(200, "text/html", HTML_PAGE);
    });

    // GET /api/data → JSON
    server.on("/api/data", HTTP_GET, []() {
        server.sendHeader("Access-Control-Allow-Origin", "*");
        server.sendHeader("Cache-Control", "no-cache");
        server.send(200, "application/json", buildJSONResponse());
    });

    // GET /api/health → simple health check
    server.on("/api/health", HTTP_GET, []() {
        server.send(200, "application/json", "{\"status\":\"ok\"}");
    });

    // 404 handler
    server.onNotFound([]() {
        server.send(404, "text/plain", "Not Found");
    });

    server.begin();
    Serial.println(F("[HTTP] Web server started on port 80"));
}

// =============================================================================
//  setup()
// =============================================================================
void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println(F("\n===== CogEdge ESP32 Booting ====="));

    // GPIO setup
    pinMode(LED_GREEN,  OUTPUT);
    pinMode(LED_YELLOW, OUTPUT);
    pinMode(LED_RED,    OUTPUT);
    pinMode(BUZZER_PIN, OUTPUT);
    digitalWrite(LED_GREEN,  LOW);
    digitalWrite(LED_YELLOW, LOW);
    digitalWrite(LED_RED,    LOW);
    digitalWrite(BUZZER_PIN, LOW);

    // OLED
    Wire.begin();
    if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
        Serial.println(F("[ERR] OLED not found! Check wiring or OLED_ADDR."));
    } else {
        Serial.println(F("[OK] OLED initialized"));
    }
    oled.setTextWrap(false);

    // Boot animation (shows title + LED sequence)
    bootAnimation();

    // I2S + Mel filterbank
    initI2S();
    buildMelFilterbank();

    // Initialise MFCC array
    for (int i = 0; i < NUM_MFCC; i++) g_mfcc[i] = 0.0f;
    for (int i = 0; i < 6; i++) g_emotionScores[i] = 1.0f / 6.0f;

    // WiFi
    oled.clearDisplay();
    oled.setTextSize(1);
    oled.setCursor(0, 20);
    oled.printf("WiFi: %s", WIFI_SSID);
    oled.setCursor(0, 32);
    oled.print(F("Connecting..."));
    oled.display();

    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.print(F("[WiFi] Connecting"));

    int wifiAttempts = 0;
    while (WiFi.status() != WL_CONNECTED && wifiAttempts < 40) {
        delay(500);
        Serial.print(".");
        wifiAttempts++;
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("\n[WiFi] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
        Serial.printf("[HTTP] Dashboard: http://%s/\n", WiFi.localIP().toString().c_str());

        oled.clearDisplay();
        oled.setCursor(0, 10);
        oled.print(F("WiFi Connected!"));
        oled.setCursor(0, 24);
        oled.print(F("IP:"));
        oled.setCursor(0, 34);
        oled.print(WiFi.localIP().toString());
        oled.setCursor(0, 50);
        oled.print(F("Starting server..."));
        oled.display();
        delay(1500);

        setupWebServer();
    } else {
        Serial.println(F("\n[WARN] WiFi not connected — dashboard unavailable"));
        oled.clearDisplay();
        oled.setCursor(0, 24);
        oled.print(F("WiFi FAILED"));
        oled.setCursor(0, 36);
        oled.print(F("Check credentials"));
        oled.display();
    }

    // Show "READY" on OLED
    oled.clearDisplay();
    oled.setTextSize(1);
    oled.setCursor(0, 18);
    oled.print(F("  READY / Listening..."));
    oled.display();

    Serial.println(F("===== System Ready =====\n"));
}

// =============================================================================
//  loop()
// =============================================================================
void loop() {
    // Always handle web requests
    server.handleClient();

    // Run analysis every ANALYSIS_INTERVAL ms
    static unsigned long lastAnalysis = 0;
    unsigned long now = millis();

    if (now - lastAnalysis >= ANALYSIS_INTERVAL) {
        lastAnalysis = now;
        Serial.println(F("\n--- Starting Analysis Cycle ---"));

        if (captureAudio()) {
            extractFeatures();
            computeMFCC();
            classifyEmotion();
            predictRisk();

            updateOLED();
            updateLEDs();

            if (g_riskLevel == 2) {
                triggerAlert();
            }

            g_uptime    = millis() / 1000UL;
            g_dataReady = true;
        }
    }
}
