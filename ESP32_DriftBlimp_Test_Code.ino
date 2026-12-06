
#include <Arduino.h>
#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>

// -----------------------------------
// DRIFTBLIMP SETTINGS
// -----------------------------------

// Wi-Fi information
const char* WIFI_SSID = "Dalton";
const char* WIFI_PASSWORD = "dalton0802";

// Homebase receiver address
const char* HOMEBASE_URL =
    "http://172.20.10.13:5000/upload";

// -----------------------------------
// CAPTURE AND RETRY SETTINGS
// -----------------------------------

const unsigned long CAPTURE_INTERVAL = 5000;
const unsigned long RETRY_DELAY = 3000;

const int MAX_RETRIES = 3;

// -----------------------------------
// OV3660 CAMERA PIN CONFIGURATION
// SAME CONFIGURATION AS TEST 2
// -----------------------------------

#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1

#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM   4
#define SIOC_GPIO_NUM   5

#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM     8
#define Y3_GPIO_NUM     9
#define Y2_GPIO_NUM    11

#define VSYNC_GPIO_NUM  6
#define HREF_GPIO_NUM   7
#define PCLK_GPIO_NUM  13

// -----------------------------------
// INITIALIZE CAMERA
// -----------------------------------

bool initializeCamera() {

    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;

    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;

    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;

    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;

    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;

    config.frame_size = FRAMESIZE_VGA; // Resolution of Image
    config.jpeg_quality = 8; // Quality of Image

    config.fb_count = 1;

    config.fb_location = psramFound()
        ? CAMERA_FB_IN_PSRAM
        : CAMERA_FB_IN_DRAM;

    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

    esp_err_t result = esp_camera_init(&config);

    if (result != ESP_OK) {
        Serial.printf(
            "Camera initialization failed: 0x%x\n",
            result
        );
        return false;
    }


    // -----------------------------------
    // CAMERA IMAGE QUALITY SETTINGS
    // -----------------------------------

    sensor_t* sensor = esp_camera_sensor_get();

    if (sensor != nullptr) {

        // Enable automatic white balance
        sensor->set_whitebal(sensor, 1);

        // Enable automatic white balance gain
        sensor->set_awb_gain(sensor, 1);

        // Use automatic white balance mode
        sensor->set_wb_mode(sensor, 0);

        // Disable special color effects
        sensor->set_special_effect(sensor, 0);

        // Reduce excessive color saturation
        sensor->set_saturation(sensor, -1);

        // Keep brightness and contrast neutral
        sensor->set_brightness(sensor, 0);
        sensor->set_contrast(sensor, 0);

        Serial.println("Camera color settings applied!");
    }

    Serial.println("Camera initialized!");

    return true;
}

// -----------------------------------
// CONNECT TO WIFI
// -----------------------------------

bool connectWiFi() {

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);

    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    Serial.print("Connecting to Wi-Fi");

    unsigned long startTime = millis();

    while (WiFi.status() != WL_CONNECTED) {

        if (millis() - startTime >= 20000) {
            Serial.println();
            Serial.println("Wi-Fi connection timed out!");
            return false;
        }

        delay(500);
        Serial.print(".");
    }

    Serial.println();
    Serial.println("Wi-Fi connected!");

    Serial.print("ESP32 IP address: ");
    Serial.println(WiFi.localIP());

    return true;
}

// -----------------------------------
// CAPTURE AND TRANSMIT IMAGE
// -----------------------------------


void captureAndSendImage() {

    // -----------------------------------
    // CAPTURE IMAGE
    // -----------------------------------

    camera_fb_t* frame = esp_camera_fb_get();

    if (frame == nullptr) {
        Serial.println("Camera capture failed!");
        return;
    }

    Serial.println("Picture captured!");

    Serial.printf(
        "JPEG size: %u bytes\n",
        (unsigned int)frame->len
    );

    bool imageSent = false;

    // -----------------------------------
    // TRANSMIT IMAGE WITH RETRIES
    // -----------------------------------

    for (int attempt = 1; attempt <= MAX_RETRIES; attempt++) {

        Serial.printf(
            "Transmission attempt %d of %d\n",
            attempt,
            MAX_RETRIES
        );

        // Check Wi-Fi connection
        if (WiFi.status() != WL_CONNECTED) {

            Serial.println("Wi-Fi disconnected!");

            WiFi.reconnect();

            unsigned long startTime = millis();

            while (
                WiFi.status() != WL_CONNECTED &&
                millis() - startTime < 5000
            ) {
                delay(250);
            }
        }

        if (WiFi.status() == WL_CONNECTED) {

            HTTPClient http;

            http.begin(HOMEBASE_URL);
            http.setTimeout(5000);

            http.addHeader(
                "Content-Type",
                "image/jpeg"
            );

            int responseCode = http.POST(
                frame->buf,
                frame->len
            );

            if (responseCode == 200) {

                Serial.println(
                    "SUCCESS: Image received by homebase!"
                );

                imageSent = true;

            } else {

                Serial.printf(
                    "Transmission failed: %d\n",
                    responseCode
                );

                if (responseCode < 0) {
                    Serial.println(
                        http.errorToString(responseCode)
                    );
                }
            }

            http.end();
        }

        // Stop retrying after success
        if (imageSent) {
            break;
        }

        // Delay before another attempt
        if (attempt < MAX_RETRIES) {

            Serial.println("Retrying in 2 seconds...");

            delay(RETRY_DELAY);
        }
    }

    // -----------------------------------
    // RELEASE IMAGE MEMORY
    // -----------------------------------

    esp_camera_fb_return(frame);

    Serial.println("Image buffer released!");

    if (!imageSent) {
        Serial.println(
            "All transmission attempts failed."
        );
    }
}

// -----------------------------------
// ESP32 SETUP
// -----------------------------------

void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println();
    Serial.println("DriftBlimp Camera Test 3");

    if (!initializeCamera()) {
        Serial.println("Camera initialization failed.");

        while (true) {
            delay(1000);
        }
    }

    if (!connectWiFi()) {
        Serial.println("Wi-Fi setup failed.");

        while (true) {
            delay(1000);
        }
    }

    Serial.println("DriftBlimp automatic capture ready!");

}


// -----------------------------------
// MAIN LOOP - CONTINUOUS TRANSMISSION
// -----------------------------------

void loop() {

    Serial.println();
    Serial.println("Starting image capture cycle...");

    captureAndSendImage();

    Serial.printf("Next capture in %lu seconds...\n", CAPTURE_INTERVAL / 1000);

    delay(CAPTURE_INTERVAL);
}