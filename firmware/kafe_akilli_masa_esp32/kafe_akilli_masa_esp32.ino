/*
 * Retail Vision AI v2 — Kafe Akilli Masa ESP32 Düğümü (Firmware)
 * Donanim: ESP32 / ESP32-C3 + HX711 Yuk Hucresi (Load Cell) + Garson Cagri Butonu + RGB LED
 *
 * Giris (Input):  Masa agirligi (gram) + Cagri butonu -> POST /api/v1/sensors/ingest veya MQTT
 * Cikis (Output): retail_vision/actuators/cmd -> SetTableLed (green / blue / amber / red)
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <HX711.h>

// --- Ag & Sunucu Yapilandirmasi ---
const char* WIFI_SSID        = "ISLETME_WIFI_ADI";
const char* WIFI_PASS        = "ISLETME_WIFI_SIFRESI";
const char* SERVER_HTTP_URL  = "http://192.168.1.100:8080/api/v1/sensors/ingest";
const char* MQTT_BROKER      = "192.168.1.100";
const int   MQTT_PORT        = 1883;

// --- Dugum Kimlikleri (Rust backend ile birebir eslesir) ---
const char* NODE_ID          = "esp32_tbl_01";
const char* CAMERA_ID        = "cam_kafe_517ca1";
const char* TABLE_ID         = "auto_seat_01";

// --- Pin Tanimlari ---
const int PIN_HX711_DOUT     = 4;
const int PIN_HX711_SCK      = 5;
const int PIN_CALL_BUTTON    = 18; // Dahili PULLUP, basildiginda LOW
const int PIN_LED_R          = 25;
const int PIN_LED_G          = 26;
const int PIN_LED_B          = 27;

// Yuk hucresi kalibrasyon katsayisi (100g referans agirlik ile ayarlanir)
const float CALIBRATION_FACTOR = 420.0f;

HX711 scale;
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

unsigned long lastSendMs = 0;
bool callLatched = false;

void setRgbLed(const String& color) {
  if (color == "red") {
    digitalWrite(PIN_LED_R, HIGH); digitalWrite(PIN_LED_G, LOW);  digitalWrite(PIN_LED_B, LOW);
  } else if (color == "amber") {
    digitalWrite(PIN_LED_R, HIGH); digitalWrite(PIN_LED_G, HIGH); digitalWrite(PIN_LED_B, LOW);
  } else if (color == "blue") {
    digitalWrite(PIN_LED_R, LOW);  digitalWrite(PIN_LED_G, LOW);  digitalWrite(PIN_LED_B, HIGH);
  } else {
    // Varsayilan: green (Musait)
    digitalWrite(PIN_LED_R, LOW);  digitalWrite(PIN_LED_G, HIGH); digitalWrite(PIN_LED_B, LOW);
  }
}

// Rust backend'den gelen cikis (aktuator) komutlarini dinler
void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, payload, length) != DeserializationError::Ok) return;

  const char* actionType = doc["action_type"] | "";
  const char* targetTbl  = doc["table_id"] | "";
  if (String(actionType) == "set_table_led" && String(targetTbl) == TABLE_ID) {
    String color = doc["color"] | "green";
    setRgbLed(color);
    if (color == "green") {
      callLatched = false; // Masa temizlendi -> cagri sifirlanir
    }
  }
}

void sendTelemetry(float loadGrams, bool waiterCall) {
  StaticJsonDocument<256> doc;
  doc["packet_type"] = "smart_table";
  doc["node_id"]     = NODE_ID;
  doc["camera_id"]   = CAMERA_ID;
  doc["table_id"]    = TABLE_ID;
  doc["load_grams"]  = max(0.0f, loadGrams);
  doc["waiter_call"] = waiterCall;
  doc["battery_pct"] = 96;

  String jsonBody;
  serializeJson(doc, jsonBody);

  // 1) MQTT bagliysa dogrudan broker'a yayinla
  if (mqtt.connected()) {
    mqtt.publish("retail_vision/sensors/smart_table", jsonBody.c_str());
    return;
  }

  // 2) MQTT yoksa dogrudan Rust HTTP REST ucuna gonder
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
  pinMode(PIN_CALL_BUTTON, INPUT_PULLUP);
  pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_LED_G, OUTPUT);
  pinMode(PIN_LED_B, OUTPUT);
  setRgbLed("green");

  scale.begin(PIN_HX711_DOUT, PIN_HX711_SCK);
  scale.set_scale(CALIBRATION_FACTOR);
  scale.tare(); // Bos masa sifirlama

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

  if (digitalRead(PIN_CALL_BUTTON) == LOW) {
    callLatched = true;
    setRgbLed("red");
  }

  // Her 2 saniyede bir agirlik ve cagri durumunu Rust backend'e ilet
  if (millis() - lastSendMs >= 2000) {
    lastSendMs = millis();
    float grams = scale.is_ready() ? scale.get_units(5) : 0.0f;
    sendTelemetry(grams, callLatched);
  }
}
