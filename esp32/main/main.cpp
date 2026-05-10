#include <cstdio>

#include "camera_pins.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "image_preprocess.h"
#include "model_inference.h"
#include "recipe_recommender.h"

static const char* TAG = "tinyrecipe";

static bool init_camera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = CAM_PIN_D0;
  config.pin_d1 = CAM_PIN_D1;
  config.pin_d2 = CAM_PIN_D2;
  config.pin_d3 = CAM_PIN_D3;
  config.pin_d4 = CAM_PIN_D4;
  config.pin_d5 = CAM_PIN_D5;
  config.pin_d6 = CAM_PIN_D6;
  config.pin_d7 = CAM_PIN_D7;
  config.pin_xclk = CAM_PIN_XCLK;
  config.pin_pclk = CAM_PIN_PCLK;
  config.pin_vsync = CAM_PIN_VSYNC;
  config.pin_href = CAM_PIN_HREF;
  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;
  config.pin_pwdn = CAM_PIN_PWDN;
  config.pin_reset = CAM_PIN_RESET;
  config.xclk_freq_hz = CAM_XCLK_FREQ_HZ;
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "Camera init failed: 0x%x", err);
    return false;
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor) {
    sensor->set_framesize(sensor, FRAMESIZE_QVGA);
    sensor->set_pixformat(sensor, PIXFORMAT_RGB565);
    // OV3660 modules often need vertical flip depending on lens orientation.
    // Toggle these if your preview/debug image is upside down or mirrored.
    sensor->set_vflip(sensor, 0);
    sensor->set_hmirror(sensor, 0);
  }

  ESP_LOGI(TAG, "Camera initialized.");
  return true;
}

static void run_once() {
  if (!model_is_ready()) {
    ESP_LOGE(TAG, "Model is not ready.");
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    ESP_LOGE(TAG, "Camera capture failed.");
    return;
  }
  ESP_LOGI(TAG, "Captured frame: %ux%u len=%u format=%d", fb->width, fb->height, fb->len, fb->format);

  int8_t* input = model_input_buffer();
  if (!input) {
    ESP_LOGE(TAG, "Model input is not int8 or unavailable.");
    esp_camera_fb_return(fb);
    return;
  }

  const int width = model_input_width();
  const int height = model_input_height();
  const int channels = model_input_channels();
  if (width <= 0 || height <= 0 || channels != 3) {
    ESP_LOGE(TAG, "Unexpected model input shape: %dx%dx%d", width, height, channels);
    esp_camera_fb_return(fb);
    return;
  }

  int64_t t0 = esp_timer_get_time();
  bool ok = preprocess_camera_frame_to_model_input(fb, input, width, height);
  esp_camera_fb_return(fb);
  if (!ok) return;

  int64_t t1 = esp_timer_get_time();
  if (!model_invoke()) {
    ESP_LOGE(TAG, "Model invoke failed.");
    return;
  }
  int64_t t2 = esp_timer_get_time();

  IngredientScore topk[5];
  model_get_topk(topk, 5);
  ESP_LOGI(TAG, "Top predictions:");
  for (int i = 0; i < 5; ++i) {
    ESP_LOGI(TAG, "  %d: index=%d score=%.4f", i + 1, topk[i].index, topk[i].score);
  }

  uint64_t detected = detected_mask_from_topk(topk, 5, 0.25f, 1);
  print_recommendations(detected, 5);

  ESP_LOGI(TAG, "preprocess=%lld ms inference=%lld ms",
           (t1 - t0) / 1000, (t2 - t1) / 1000);
}

extern "C" void app_main(void) {
  ESP_LOGI(TAG, "TinyRecipe ESP32-S3-CAM boot.");
  ESP_LOGI(TAG, "SD card is not required in this firmware.");

  if (!init_camera()) {
    ESP_LOGE(TAG, "Stop: camera failed.");
    return;
  }
  if (!model_init()) {
    ESP_LOGE(TAG, "Stop: model failed.");
    return;
  }

  while (true) {
    run_once();
    vTaskDelay(pdMS_TO_TICKS(5000));
  }
}
