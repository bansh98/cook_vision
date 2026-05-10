idf_component_register(
    SRCS
        "main.cpp"
        "model_inference.cpp"
        "image_preprocess.cpp"
        "recipe_recommender.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp32-camera esp_timer
)
