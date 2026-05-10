#pragma once

// ESP32-S3-CAM schematic mapping, OV3660/OV2640 parallel camera connector.
// Schematic nets:
// CAM_SIOD GPIO4, CAM_SIOC GPIO5, CAM_VSYNC GPIO6, CAM_HREF GPIO7,
// CAM_XCLK GPIO15, CAM_Y9 GPIO16, CAM_Y8 GPIO8, CAM_Y7 GPIO17,
// CAM_Y6 GPIO18, CAM_Y5 GPIO10, CAM_Y4 GPIO9, CAM_Y3 GPIO11,
// CAM_Y2 GPIO12, CAM_PCLK GPIO13. OV_PWDN is pulled through hardware.

#define CAM_PIN_PWDN    -1
#define CAM_PIN_RESET   -1
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD    4
#define CAM_PIN_SIOC    5

#define CAM_PIN_D7      16
#define CAM_PIN_D6      8
#define CAM_PIN_D5      17
#define CAM_PIN_D4      18
#define CAM_PIN_D3      10
#define CAM_PIN_D2      9
#define CAM_PIN_D1      11
#define CAM_PIN_D0      12
#define CAM_PIN_VSYNC   6
#define CAM_PIN_HREF    7
#define CAM_PIN_PCLK    13

#define CAM_XCLK_FREQ_HZ 20000000
