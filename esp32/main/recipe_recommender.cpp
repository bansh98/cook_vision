#include "recipe_recommender.h"

#include <algorithm>
#include <cstdio>

#include "core_recipe_table.h"
#include "esp_log.h"

static const char* TAG = "recipes";

static int popcount64(uint64_t value) {
  int count = 0;
  while (value) {
    value &= value - 1;
    ++count;
  }
  return count;
}

uint64_t detected_mask_from_topk(const IngredientScore* topk, int k, float threshold, int min_keep) {
  uint64_t mask = 0;
  if (!topk || k <= 0) return mask;
  for (int i = 0; i < k; ++i) {
    if (topk[i].index < 0 || topk[i].index >= CORE_INGREDIENT_COUNT) continue;
    if (topk[i].score >= threshold || i < min_keep) {
      mask |= (UINT64_C(1) << topk[i].index);
    }
  }
  return mask;
}

void print_recommendations(uint64_t detected_mask, int max_results) {
  if (detected_mask == 0) {
    ESP_LOGW(TAG, "No ingredients selected.");
    return;
  }

  ESP_LOGI(TAG, "Detected ingredients:");
  for (int i = 0; i < CORE_INGREDIENT_COUNT; ++i) {
    if (detected_mask & (UINT64_C(1) << i)) {
      ESP_LOGI(TAG, "  - %s", CORE_INGREDIENT_NAMES[i]);
    }
  }

  struct Candidate {
    int recipe_index;
    float score;
    int matched;
    int missing;
  };

  Candidate best[8];
  const int limit = std::min(max_results, static_cast<int>(sizeof(best) / sizeof(best[0])));
  for (int i = 0; i < limit; ++i) best[i] = {-1, -1.0f, 0, 0};

  const int detected_count = std::max(1, popcount64(detected_mask));
  for (int i = 0; i < CORE_RECIPE_COUNT; ++i) {
    const uint64_t recipe_mask = CORE_RECIPES[i].ingredient_mask;
    const uint64_t matched_mask = detected_mask & recipe_mask;
    const int matched = popcount64(matched_mask);
    if (matched == 0) continue;
    const int recipe_count = std::max(1, popcount64(recipe_mask));
    const float precision = static_cast<float>(matched) / detected_count;
    const float recall = static_cast<float>(matched) / recipe_count;
    const float score = precision * 0.60f + recall * 0.40f;
    const int missing = recipe_count - matched;

    for (int j = 0; j < limit; ++j) {
      if (score > best[j].score || (score == best[j].score && missing < best[j].missing)) {
        for (int m = limit - 1; m > j; --m) best[m] = best[m - 1];
        best[j] = {i, score, matched, missing};
        break;
      }
    }
  }

  ESP_LOGI(TAG, "Recommendations:");
  for (int i = 0; i < limit; ++i) {
    if (best[i].recipe_index < 0) continue;
    const CoreRecipe& recipe = CORE_RECIPES[best[i].recipe_index];
    ESP_LOGI(TAG, "%d. %s (%s), score=%.3f matched=%d missing=%d",
             i + 1, recipe.name, recipe.id, best[i].score, best[i].matched, best[i].missing);
  }
}
