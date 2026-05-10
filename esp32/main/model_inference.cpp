#include "model_inference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "esp_log.h"
#include "esp_heap_caps.h"
#include "model_data.h"

#if __has_include("tensorflow/lite/micro/micro_interpreter.h")
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#define TINYRECIPE_HAS_TFLM 1
#else
#define TINYRECIPE_HAS_TFLM 0
#endif

static const char* TAG = "model";

#if TINYRECIPE_HAS_TFLM
namespace {
constexpr int kTensorArenaSize = 2 * 1024 * 1024;
static uint8_t* tensor_arena = nullptr;

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Keep the resolver broad while validating the exported model. Reduce later
// after checking the actual ops with TFLite tooling.
tflite::MicroMutableOpResolver<20> resolver;
uint8_t interpreter_buffer[sizeof(tflite::MicroInterpreter)];

float dequantize_output(int index) {
  if (!output) return 0.0f;
  if (output->type == kTfLiteInt8) {
    return (static_cast<int>(output->data.int8[index]) - output->params.zero_point) * output->params.scale;
  }
  if (output->type == kTfLiteUInt8) {
    return (static_cast<int>(output->data.uint8[index]) - output->params.zero_point) * output->params.scale;
  }
  if (output->type == kTfLiteFloat32) {
    return output->data.f[index];
  }
  return 0.0f;
}
}  // namespace
#endif

bool model_init() {
#if TINYRECIPE_MODEL_PLACEHOLDER
  ESP_LOGE(TAG, "model_data.h is still a placeholder. Generate it from core_ingredient_detector_int8.tflite first.");
  return false;
#elif !TINYRECIPE_HAS_TFLM
  ESP_LOGE(TAG, "TensorFlow Lite Micro headers were not found. Add esp-tflite-micro as an ESP-IDF component.");
  return false;
#else
  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "TFLite schema mismatch: model=%d runtime=%d", model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddFullyConnected();
  resolver.AddAveragePool2D();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddLogistic();
  resolver.AddRelu();
  resolver.AddRelu6();
  resolver.AddMul();
  resolver.AddAdd();
  resolver.AddSub();
  resolver.AddPad();
  resolver.AddQuantize();
  resolver.AddDequantize();

  tensor_arena = static_cast<uint8_t*>(
      heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (!tensor_arena) {
    ESP_LOGE(TAG, "Failed to allocate %d bytes tensor arena in PSRAM.", kTensorArenaSize);
    return false;
  }

  interpreter = new (interpreter_buffer) tflite::MicroInterpreter(
      model, resolver, tensor_arena, kTensorArenaSize);

  TfLiteStatus status = interpreter->AllocateTensors();
  if (status != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed. Increase tensor arena or check unsupported ops.");
    return false;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  model_print_info();
  return true;
#endif
}

bool model_is_ready() {
#if TINYRECIPE_HAS_TFLM
  return input != nullptr && output != nullptr;
#else
  return false;
#endif
}

int model_input_width() {
#if TINYRECIPE_HAS_TFLM
  if (!input || input->dims->size != 4) return 0;
  return input->dims->data[2];
#else
  return 0;
#endif
}

int model_input_height() {
#if TINYRECIPE_HAS_TFLM
  if (!input || input->dims->size != 4) return 0;
  return input->dims->data[1];
#else
  return 0;
#endif
}

int model_input_channels() {
#if TINYRECIPE_HAS_TFLM
  if (!input || input->dims->size != 4) return 0;
  return input->dims->data[3];
#else
  return 0;
#endif
}

int model_output_count() {
#if TINYRECIPE_HAS_TFLM
  if (!output) return 0;
  int count = 1;
  for (int i = 0; i < output->dims->size; ++i) count *= output->dims->data[i];
  return count;
#else
  return 0;
#endif
}

int8_t* model_input_buffer() {
#if TINYRECIPE_HAS_TFLM
  if (!input || input->type != kTfLiteInt8) return nullptr;
  return input->data.int8;
#else
  return nullptr;
#endif
}

bool model_invoke() {
#if TINYRECIPE_HAS_TFLM
  return interpreter && interpreter->Invoke() == kTfLiteOk;
#else
  return false;
#endif
}

void model_get_topk(IngredientScore* topk, int k) {
  if (!topk || k <= 0) return;
  for (int i = 0; i < k; ++i) topk[i] = {-1, -1000000.0f};
#if TINYRECIPE_HAS_TFLM
  const int count = model_output_count();
  for (int i = 0; i < count; ++i) {
    const float value = dequantize_output(i);
    for (int j = 0; j < k; ++j) {
      if (value > topk[j].score) {
        for (int m = k - 1; m > j; --m) topk[m] = topk[m - 1];
        topk[j] = {i, value};
        break;
      }
    }
  }
#endif
}

void model_print_info() {
#if TINYRECIPE_HAS_TFLM
  if (!input || !output) return;
  ESP_LOGI(TAG, "input type=%d dims=%d", input->type, input->dims->size);
  for (int i = 0; i < input->dims->size; ++i) ESP_LOGI(TAG, "input dim[%d]=%d", i, input->dims->data[i]);
  ESP_LOGI(TAG, "input quant scale=%f zero=%d", input->params.scale, input->params.zero_point);
  ESP_LOGI(TAG, "output type=%d count=%d", output->type, model_output_count());
  ESP_LOGI(TAG, "output quant scale=%f zero=%d", output->params.scale, output->params.zero_point);
#endif
}
