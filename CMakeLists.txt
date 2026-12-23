cmake_minimum_required(VERSION 3.22)

project(Stemline VERSION 0.4.0 LANGUAGES C CXX OBJC OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum macOS version")

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    message(WARNING "This prototype targets Apple Silicon macOS. The plug-in may configure but native MLX inference requires macOS arm64.")
endif()

set(STEMLINE_ARA_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ARA_SDK" CACHE PATH "Path to Celemony ARA SDK (releases/2.3.0)")
set(STEMLINE_JUCE_VERSION "8.0.15" CACHE STRING "JUCE version fetched when FETCHCONTENT_SOURCE_DIR_JUCE is not supplied")

if(NOT EXISTS "${STEMLINE_ARA_SDK_DIR}/ARA_API/ARAInterface.h")
    message(FATAL_ERROR "ARA SDK was not found at ${STEMLINE_ARA_SDK_DIR}. Run scripts/bootstrap_sources.sh first.")
endif()

include(FetchContent)
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG ${STEMLINE_JUCE_VERSION}
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(JUCE)

# ARA 2.3 must be registered before any JUCE target is created.
juce_set_ara_sdk_path("${STEMLINE_ARA_SDK_DIR}")

# The curated catalog and verified model configurations are embedded so an
# installed plug-in never depends on mutable upstream config URLs at run time.
juce_add_binary_data(StemlineResources
    HEADER_NAME StemlineResources.h
    NAMESPACE StemlineResources
    SOURCES
        resources/models.json
        resources/configs/htdemucs_4.yaml
        resources/configs/scnet_small.yaml
        resources/configs/bs_roformer_vocals.yaml
        resources/configs/bs_roformer_4.yaml
        resources/configs/mdx23c_drumsep.yaml
        resources/configs/melband_dereverb.yaml
        resources/configs/melband_denoise.yaml
)

add_library(stemline_core STATIC
    Source/AppPaths.cpp
    Source/ModelCatalog.cpp
    Source/Engine/Sha256.cpp
    Source/Engine/EnsembleMixer.cpp
    Source/Engine/MixdownExporter.cpp
    Source/Engine/ModelManager.cpp
    Source/Engine/OriginalPlayback.cpp
    Source/Engine/RenderCache.cpp
    Source/Engine/RenderedMixdownLibrary.cpp
    Source/Engine/SeparationJob.cpp
    Source/Engine/Session.cpp
    Source/Engine/StemFiles.cpp
    Source/Engine/WaveformData.cpp
)

target_include_directories(stemline_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Source")
target_compile_definitions(stemline_core
    PRIVATE
        JUCE_STANDALONE_APPLICATION=0
        JUCE_USE_CURL=0
        JUCE_WEB_BROWSER=0
)
target_link_libraries(stemline_core
    PUBLIC
        StemlineResources
        juce::juce_core
        juce::juce_audio_basics
        juce::juce_audio_formats
        juce::juce_data_structures
        juce::juce_events
    PRIVATE
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

juce_add_plugin(Stemline
    PRODUCT_NAME "Stemline"
    COMPANY_NAME "Luciano Dato"
    BUNDLE_ID "com.lucianodato.stemline"
    VERSION "${PROJECT_VERSION}"
    PLUGIN_MANUFACTURER_CODE Ldad
    PLUGIN_CODE Stml
    FORMATS AU VST3
    IS_ARA_EFFECT TRUE
    # REAPER only reports item playrate/stretch through ARAPlaybackRegion
    # geometry when the factory accepts transformed playback regions. Accept
    # the request so it is observable, then fail closed with the explicit
    # unsupported-stretch state instead of playing a truncated normal-speed
    # region (cached stems and Original both require 1:1 timeline geometry).
    ARA_TRANSFORMATION_FLAGS kARAPlaybackTransformationTimestretch
    IS_SYNTH FALSE
    IS_MIDI_EFFECT FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    DESCRIPTION "Local, Apple Silicon stem separation inside your DAW"
)

target_sources(Stemline PRIVATE
    Source/Plugin/StemlineProcessor.cpp
    Source/Plugin/StemlinePluginEditor.cpp
    Source/UI/StemlineEditor.cpp
    Source/ARA/StemlineDocumentController.cpp
    Source/ARA/StemlinePlaybackRenderer.cpp
)

target_include_directories(Stemline PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Source")
target_compile_definitions(Stemline
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_DISPLAY_SPLASH_SCREEN=0
        JUCE_MODAL_LOOPS_PERMITTED=0
)
target_link_libraries(Stemline
    PUBLIC
        stemline_core
        juce::juce_audio_processors
        juce::juce_audio_processors_headless
        juce::juce_gui_basics
        juce::juce_gui_extra
    PRIVATE
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

juce_generate_juce_header(Stemline)

# Standalone desktop app: the same editor, model manager and native engines
# without a DAW or ARA host. It opens/drops audio files, plays the original or
# cached stems through the default output device and drags stems/mixes out.
juce_add_gui_app(StemlineDesktop
    PRODUCT_NAME "Stemline"
    COMPANY_NAME "Luciano Dato"
    BUNDLE_ID "com.lucianodato.stemline.desktop"
    VERSION "${PROJECT_VERSION}"
    ICON_BIG "${CMAKE_CURRENT_SOURCE_DIR}/resources/StemlineIcon.png"
    DOCUMENT_EXTENSIONS wav aif aiff flac mp3 m4a ogg
    NEEDS_WEB_BROWSER FALSE
    NEEDS_CURL FALSE
    DESCRIPTION "Standalone Apple Silicon stem separation"
)

target_sources(StemlineDesktop PRIVATE
    Source/Desktop/DesktopApp.cpp
    Source/Desktop/StandaloneBackend.cpp
    Source/UI/StemlineEditor.cpp
)

target_include_directories(StemlineDesktop PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Source")
target_compile_definitions(StemlineDesktop
    PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_DISPLAY_SPLASH_SCREEN=0
        JUCE_MODAL_LOOPS_PERMITTED=0
        JUCE_APPLICATION_NAME_STRING="$<TARGET_PROPERTY:StemlineDesktop,JUCE_PRODUCT_NAME>"
        JUCE_APPLICATION_VERSION_STRING="$<TARGET_PROPERTY:StemlineDesktop,JUCE_VERSION>"
)
target_link_libraries(StemlineDesktop
    PRIVATE
        stemline_core
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_gui_basics
        juce::juce_gui_extra
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

option(STEMLINE_BUILD_TESTS "Build Stemline's native engine unit tests" OFF)
if(STEMLINE_BUILD_TESTS)
    add_executable(stemline_engine_tests tests/ensemble_mixer_test.cpp)
    target_link_libraries(stemline_engine_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_engine_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_stem_files_tests tests/stem_files_test.cpp)
    target_link_libraries(stemline_stem_files_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_stem_files_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_mixdown_tests tests/mixdown_export_test.cpp)
    target_link_libraries(stemline_mixdown_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_mixdown_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_waveform_tests tests/waveform_preview_test.cpp)
    target_link_libraries(stemline_waveform_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_waveform_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_model_sources_tests tests/model_sources_test.cpp)
    target_link_libraries(stemline_model_sources_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_model_sources_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_original_playback_tests tests/original_playback_test.cpp)
    target_link_libraries(stemline_original_playback_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_original_playback_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_rendered_mixdowns_tests tests/rendered_mixdowns_test.cpp)
    target_link_libraries(stemline_rendered_mixdowns_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_rendered_mixdowns_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    add_executable(stemline_separation_job_tests tests/separation_job_control_test.cpp)
    target_link_libraries(stemline_separation_job_tests PRIVATE stemline_core)
    target_compile_definitions(stemline_separation_job_tests PRIVATE JUCE_STANDALONE_APPLICATION=1)

    # Opt-in end-to-end check that actually launches both native MLX helpers
    # on a WAV file. Requires installed weights and runtime; not run by ctest.
    add_executable(stemline_ensemble_e2e tests/ensemble_e2e_test.cpp)
    target_link_libraries(stemline_ensemble_e2e PRIVATE stemline_core)
    target_compile_definitions(stemline_ensemble_e2e PRIVATE JUCE_STANDALONE_APPLICATION=1)

    # Opt-in end-to-end check for a single native model (MDX23C DrumSep).
    add_executable(stemline_model_e2e tests/model_job_e2e_test.cpp)
    target_link_libraries(stemline_model_e2e PRIVATE stemline_core)
    target_compile_definitions(stemline_model_e2e PRIVATE JUCE_STANDALONE_APPLICATION=1)
endif()
