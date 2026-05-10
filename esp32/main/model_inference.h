#pragma once

#include <cstdint>

struct IngredientScore {
  int index;
  float score;
};

bool model_init();
bool model_is_ready();
int model_input_width();
int model_input_height();
int model_input_channels();
int model_output_count();
int8_t* model_input_buffer();
bool model_invoke();
void model_get_topk(IngredientScore* topk, int k);
void model_print_info();
