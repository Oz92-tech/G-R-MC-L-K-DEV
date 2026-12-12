/*
 * Retail Vision AI v2 — Market Kapi Lazer Sayaci & Kasa Uyari Panosu ESP32 Düğümü
 * Donanim: ESP32 + VL53L1X ToF Lazer Mesafe Sensoru + Kasa Yonlendirme LED / Buzzer
 *
 * Giris (Input):  Cift bolgeli lazer gecis yonu -> POST /api/v1/sensors/ingest (packet_type: "door_tof")
 * Cikis (Output): retail_vision/actuators/cmd -> SetCheckoutSign (kasa sayisi + buzzer)
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <VL53L1X.h>

// --- Ag & Sunucu Yapilandirmasi ---
const char* WIFI_SSID        = "ISLETME_WIFI_ADI";
const char* WIFI_PASS        = "ISLETME_WIFI_SIFRESI";
const char* SERVER_HTTP_URL  = "http://192.168.1.100:8080/api/v1/sensors/ingest";
const char* MQTT_BROKER      = "192.168.1.100";
const int   MQTT_PORT        = 1883;

// --- Dugum Kimlikleri ---
const char* NODE_ID          = "esp32_door_tof_01";
const char* CAMERA_ID        = "cam_supermarket1_5fbe24";

// --- Pin Tanimlari ---
const int PIN_LED_CHECKOUT_2 = 16; // 2. kasa acik/uyari LED'i
const int PIN_LED_CHECKOUT_3 = 17; // 3. kasa acik/uyari LED'i
const int PIN_BUZZER         = 19; // Darbogaz sesli uyari

// Kapi esigi mesafe esigi (mm): kisi gecerken mesafe bu degerin altina duser
const uint16_t DOOR_THRESHOLD_MM = 1400;

VL53L1X tof;
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

unsigned long lastFlushMs = 0;
uint32_t pendingEntries = 0;
uint32_t pendingExits   = 0;
uint16_t lastDistMm     = 2000;
bool personInBeam       = false;

// Rust backend'den gelen kasa yonlendirme komutlarini uygular
void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, payload, length) != DeserializationError::Ok) return;

  const char* actionType = doc["action_type"] | "";
  if (String(actionType) == "set_checkout_sign") {
    int checkouts = doc["recommended_checkouts"] | 1;
    bool buzzer   = doc["buzzer"] | false;

    digitalWrite(PIN_LED_CHECKOUT_2, checkouts >= 2 ? HIGH : LOW);
    digitalWrite(PIN_LED_CHECKOUT_3, checkouts >= 3 ? HIGH : LOW);
    if (buzzer) {
      tone(PIN_BUZZER, 2200, 250);
    }
  }
}

void sendDoorPacket(uint32_t entriesDelta, uint32_t exitsDelta, uint16_t distMm) {
  StaticJsonDocument<256> doc;
  doc["packet_type"]   = "door_tof";
  doc["node_id"]       = NODE_ID;
  doc["camera_id"]     = CAMERA_ID;
  doc["entries_delta"] = entriesDelta;
  doc["exits_delta"]   = exitsDelta;
  doc["distance_mm"]   = distMm;

  String jsonBody;
  serializeJson(doc, jsonBody);

  if (mqtt.connected()) {
    mqtt.publish("retail_vision/sensors/door_tof", jsonBody.c_str());
    return;
  }

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(SERVER_HTTP_URL);
    http.addHeader("Content-Type", "application/json");
    http.POST(jsonBody);
    http.end();
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_CHECKOUT_2, OUTPUT);
  pinMode(PIN_LED_CHECKOUT_3, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  Wire.begin();
  tof.setTimeout(500);
  if (tof.init()) {
    tof.setDistanceMode(VL53L1X::Medium);
    tof.setMeasurementTimingBudget(33000); // ~30 Hz hizli kapi okuma
    tof.startContinuous(35);
  }

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
  }

  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);
}

void loop() {
  if (!mqtt.connected() && WiFi.status() == WL_CONNECTED) {
    if (mqtt.connect(NODE_ID)) {
      mqtt.subscribe("retail_vision/actuators/cmd");
    }
  }
  mqtt.loop();

  uint16_t dist = tof.read();
  if (!tof.timeoutOccurred()) {
    lastDistMm = dist;
    if (dist < DOOR_THRESHOLD_MM && !personInBeam) {
      personInBeam = true;
      pendingEntries += 1; // Cift ROI bolge eklendiginde giris/cikis yonu ayrilir
    } else if (dist >= DOOR_THRESHOLD_MM + 120) {
      personInBeam = false;
    }
  }

  // Her 3 saniyede bir biriken gecisleri Rust backend'e ilet
  if (millis() - lastFlushMs >= 3000) {
    lastFlushMs = millis();
    if (pendingEntries > 0 || pendingExits > 0) {
      sendDoorPacket(pendingEntries, pendingExits, lastDistMm);
      pendingEntries = 0;
      pendingExits = 0;
    }
  }
}
