#include "image_preprocess.h"

#include <algorithm>
#include <cstring>

#include "esp_log.h"
#include "img_converters.h"

static const char* TAG = "preprocess";

static inline int8_t quantize_from_u8(uint8_t value) {
  // Training normalized RGB with (x / 255 - 0.5) / 0.5 = x / 127.5 - 1.
  // Full-int8 model conversion commonly has input scale near 1/127.5 and zero near 0.
  // This maps 0..255 to roughly -128..127. Check against the actual input tensor
  // scale/zero point during the fixed-image parity test.
  int value_i = static_cast<int>(value) - 128;
  return static_cast<int8_t>(std::max(-128, std::min(127, value_i)));
}

bool preprocess_camera_frame_to_model_input(const camera_fb_t* fb, int8_t* output, int width, int height) {
  if (!fb || !output || width <= 0 || height <= 0) return false;

  uint8_t* rgb = nullptr;
  bool ok = fmt2rgb888(fb->buf, fb->len, fb->format, &rgb);
  if (!ok || rgb == nullptr) {
    ESP_LOGE(TAG, "fmt2rgb888 failed, format=%d len=%u", fb->format, fb->len);
    return false;
  }

  const int src_w = fb->width;
  const int src_h = fb->height;
  const int side = std::min(src_w, src_h);
  const int x0 = (src_w - side) / 2;
  const int y0 = (src_h - side) / 2;

  for (int y = 0; y < height; ++y) {
    const int sy = y0 + (y * side) / height;
    for (int x = 0; x < width; ++x) {
      const int sx = x0 + (x * side) / width;
      const int src_index = (sy * src_w + sx) * 3;
      const int dst_index = (y * width + x) * 3;
      output[dst_index + 0] = quantize_from_u8(rgb[src_index + 0]);
      output[dst_index + 1] = quantize_from_u8(rgb[src_index + 1]);
      output[dst_index + 2] = quantize_from_u8(rgb[src_index + 2]);
    }
  }

  free(rgb);
  return true;
}
