// ESP32 Wi-Fi Bridge & Web Server cho SpotMicro
// Nhiem vu duy nhat: phat Wi-Fi (SoftAP + tuy chon STA), phuc vu giao dien Web dieu khien + Calib Servo,
// va chuyen tiep lenh / telemetry 2 chieu voi STM32H523 qua UART2 (GPIO16 RX2 <-> PA2 TX, GPIO17 TX2 <-> PA3 RX).
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include "web_ui.h"

// ---- Cau hinh Wi-Fi ----
static const char *AP_SSID = "SpotMicro-Robot";
static const char *AP_PASS = "12345678";
// Tuy chon: dien Wi-Fi nha de truy cap cung mang LAN (de rong "" thi chi dung AP 192.168.4.1)
static const char *STA_SSID = "";
static const char *STA_PASS = "";

static HardwareSerial stm(2);
static WebServer server(80);

static String lastTelJson = "{\"st\":\"WAIT_STM32\",\"v\":0,\"p\":0,\"r\":0,\"hz\":0,\"sv\":0,\"imu\":0,\"vmc\":1,\"slp\":1,\"rec\":1,\"rg\":270,\"z0\":0,\"c\":[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],\"z\":[1500,1500,1500,1500,1500,1500,1500,1500,1500,1500,1500,1500],\"sg\":[1,1,1,1,1,1,1,1,1,1,1,1],\"id\":[1,2,3,4,5,6,7,8,9,10,11,12],\"q\":[0,0,0,0,0,0,0,0,0,0,0,0],\"msg\":\"Dang cho ket noi STM32 (UART2)...\"}";
static String lastReply = "";
static uint32_t lastReplyMs = 0;
static uint32_t lastTelMs = 0;

// Lenh van toc gan nhat tu web (gui giu nhip 10 Hz; mat web > 600 ms -> ngung gui, STM32 tu dung)
static float cmdVx = 0, cmdVy = 0, cmdWz = 0;
static uint32_t lastCmdWebMs = 0;
static uint32_t lastSendVMs = 0;

static void addCors() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

static void drainStm() {
  static String line;
  while (stm.available()) {
    char c = (char)stm.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (line.startsWith("@T")) {
        lastTelJson = line.substring(2);
        lastTelMs = millis();
      } else if (line.startsWith("@R ")) {
        if (lastReply.length() > 600) lastReply = "";
        if (lastReply.length()) lastReply += "\n";
        lastReply += line.substring(3);
        lastReplyMs = millis();
      }
      line = "";
    } else if (line.length() < 768) {
      line += c;
    }
  }
}

static String extractJsonField(const String &body, const char *key) {
  String pat = String("\"") + key + "\"";
  int p = body.indexOf(pat);
  if (p < 0) return "";
  p = body.indexOf(':', p + pat.length());
  if (p < 0) return "";
  while (p + 1 < (int)body.length() && (body[p + 1] == ' ' || body[p + 1] == '\t')) p++;
  if (p + 1 >= (int)body.length() || body[p + 1] != '"') return "";
  int s = p + 2;
  int e = body.indexOf('"', s);
  return e > s ? body.substring(s, e) : "";
}

static String escapeJson(const String &s) {
  String out;
  out.reserve(s.length() + 8);
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c >= 32) out += c;
  }
  return out;
}

static void handleRoot() {
  addCors();
  server.send_P(200, "text/html; charset=utf-8", WEB_UI_HTML);
}

static void handleStatus() {
  addCors();
  // Tra JSON nguyen ban tu STM32 (kem tuong thich sim_panel.html voi truong counts/state)
  server.send(200, "application/json; charset=utf-8", lastTelJson);
}

static void handleCmd() {
  addCors();
  String cmd = server.hasArg("cmd") ? server.arg("cmd") : extractJsonField(server.arg("plain"), "cmd");
  cmd.trim();
  if (!cmd.length()) {
    server.send(400, "application/json", "{\"ok\":false,\"reply\":\"lenh rong\"}");
    return;
  }
  if (cmd == "stop" || cmd == "release") {
    cmdVx = cmdVy = cmdWz = 0;
    lastCmdWebMs = 0;
  }
  lastReply = "";
  stm.println(cmd);
  // Cho toi da 140 ms de gom phan hoi ngan tu STM32 (scan/save/jog...)
  uint32_t t0 = millis();
  while (millis() - t0 < 140) {
    drainStm();
    if (lastReply.length() && millis() - lastReplyMs > 25) break;
    delay(2);
  }
  String resp = "{\"ok\":true,\"reply\":\"" + escapeJson(lastReply) + "\"}";
  server.send(200, "application/json; charset=utf-8", resp);
}

static void handleVel() {
  addCors();
  if (server.hasArg("vx")) cmdVx = server.arg("vx").toFloat();
  if (server.hasArg("vy")) cmdVy = server.arg("vy").toFloat();
  if (server.hasArg("wz")) cmdWz = server.arg("wz").toFloat();
  lastCmdWebMs = millis();
  char buf[48];
  snprintf(buf, sizeof(buf), "v %.3f %.3f %.3f\n", cmdVx, cmdVy, cmdWz);
  stm.print(buf);
  lastSendVMs = millis();
  server.send(200, "application/json", "{\"ok\":true}");
}

static void handleOptions() {
  addCors();
  server.send(204);
}

void setup() {
  Serial.begin(115200);
  stm.begin(STM_BAUD, SERIAL_8N1, STM_RX_PIN, STM_TX_PIN);
  stm.setRxBufferSize(1024);

  if (strlen(STA_SSID) > 0) {
    WiFi.mode(WIFI_AP_STA);
    WiFi.begin(STA_SSID, STA_PASS);
  } else {
    WiFi.mode(WIFI_AP);
  }
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("SpotMicro ESP32 Wi-Fi AP: %s | IP: %s\n", AP_SSID, WiFi.softAPIP().toString().c_str());

  server.on("/", HTTP_GET, handleRoot);
  server.on("/api/status", HTTP_GET, handleStatus);
  server.on("/api/cmd", HTTP_POST, handleCmd);
  server.on("/api/v", HTTP_POST, handleVel);
  server.on("/api/status", HTTP_OPTIONS, handleOptions);
  server.on("/api/cmd", HTTP_OPTIONS, handleOptions);
  server.on("/api/v", HTTP_OPTIONS, handleOptions);
  server.begin();
}

void loop() {
  drainStm();
  server.handleClient();

  // Cau noi USB debug: go lenh tu Serial Monitor cua ESP32 van gui thang xuong STM32
  while (Serial.available()) stm.write(Serial.read());

  // Giu nhip lenh van toc 10 Hz neu web con dang giu lenh (< 600 ms)
  uint32_t ms = millis();
  if (lastCmdWebMs && (ms - lastCmdWebMs < 600) && (ms - lastSendVMs >= 100)) {
    lastSendVMs = ms;
    char buf[48];
    snprintf(buf, sizeof(buf), "v %.3f %.3f %.3f\n", cmdVx, cmdVy, cmdWz);
    stm.print(buf);
  }
}
