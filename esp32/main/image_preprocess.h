#pragma once

#include <cstdint>

#include "esp_camera.h"

bool preprocess_camera_frame_to_model_input(const camera_fb_t* fb, int8_t* output, int width, int height);
