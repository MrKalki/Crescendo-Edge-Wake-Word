set(CORE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../core")

idf_component_register(
    SRCS
        "app_main.cpp"
        "wifi_audio_transport.cpp"
        "${CORE_ROOT}/src/memory_profiles/crescendo_frontend_sub250k.cpp"
        "${CORE_ROOT}/src/model_data.cpp"
        "${CORE_ROOT}/src/int8_candidate_data.cpp"
        "${CORE_ROOT}/src/joint_fusion_data.cpp"
        "${CORE_ROOT}/src/int8_candidate_model.cpp"
        "${CORE_ROOT}/src/memory_profiles/streaming_core_sub250k.cpp"
    INCLUDE_DIRS
        "."
        "${CORE_ROOT}/include"
        "${CORE_ROOT}/include/crescendo"
    REQUIRES
        driver
        esp_event
        esp_netif
        esp_timer
        esp_system
        esp_app_format
        esp_wifi
        esp_partition
        spi_flash
        esp_rom
)

target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffast-math)
target_compile_definitions(${COMPONENT_LIB} PRIVATE CRESCENDO_APPLIANCE250K=1 CRESCENDO_CANARY=1 CRESCENDO_MEMORY_PROFILE_SUB250K=1 CRESCENDO_PLATFORM250K=1 CRESCENDO_SUB250K=1)
