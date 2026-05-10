#pragma once

#include <cstdint>

#include "model_inference.h"

uint64_t detected_mask_from_topk(const IngredientScore* topk, int k, float threshold, int min_keep);
void print_recommendations(uint64_t detected_mask, int max_results);
