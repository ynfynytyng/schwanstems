cmake_minimum_required(VERSION 3.22)

# Apple Silicon only: the separation model is far too slow to be useful on Intel Macs, and
# the ONNX Runtime builds need macOS 14 or later.
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "macOS architectures")

project(SchwanStems VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# --- Things you may want to change -------------------------------------------
set(SCHWANSTEMS_COMPANY "ynfynytyng" CACHE STRING "Manufacturer name shown in the DAW")
set(SCHWANSTEMS_MANUFACTURER_CODE "Ynfy" CACHE STRING "Four-character manufacturer code")
option(SCHWANSTEMS_COPY_AFTER_BUILD "Install the plugins into the user plugin folders after building" OFF)
option(SCHWANSTEMS_BUILD_PLUGIN "Build the VST3 / AU plugin" ON)
option(SCHWANSTEMS_BUILD_TESTS "Build the engine tests" OFF)
set(SCHWANSTEMS_JUCE_PATH "" CACHE PATH "Use a local JUCE checkout instead of downloading one")
set(SCHWANSTEMS_ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH
    "ONNX Runtime folder with include/ and lib/ (scripts/fetch-onnxruntime.sh fills the default one)")
# ------------------------------------------------------------------------------

if(SCHWANSTEMS_JUCE_PATH)
    add_subdirectory(${SCHWANSTEMS_JUCE_PATH} juce EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(juce
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.9
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(juce)
endif()

# --- ONNX Runtime (runs the separation model) ---------------------------------
find_library(SCHWANSTEMS_ONNXRUNTIME_LIBRARY onnxruntime
    PATHS "${SCHWANSTEMS_ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
find_path(SCHWANSTEMS_ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h
    PATHS "${SCHWANSTEMS_ONNXRUNTIME_ROOT}/include" "${SCHWANSTEMS_ONNXRUNTIME_ROOT}/include/onnxruntime" NO_DEFAULT_PATH)
if(NOT SCHWANSTEMS_ONNXRUNTIME_LIBRARY OR NOT SCHWANSTEMS_ONNXRUNTIME_INCLUDE)
    message(FATAL_ERROR
        "ONNX Runtime was not found in ${SCHWANSTEMS_ONNXRUNTIME_ROOT}.\n"
        "Run scripts/fetch-onnxruntime.sh first, or set SCHWANSTEMS_ONNXRUNTIME_ROOT.")
endif()

add_library(schwan_onnxruntime SHARED IMPORTED)
set_target_properties(schwan_onnxruntime PROPERTIES
    IMPORTED_LOCATION "${SCHWANSTEMS_ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SCHWANSTEMS_ONNXRUNTIME_INCLUDE}")
# The file to ship inside the plugin bundle (the library itself, not a symlink to it).
get_filename_component(SCHWANSTEMS_ONNXRUNTIME_REAL "${SCHWANSTEMS_ONNXRUNTIME_LIBRARY}" REALPATH)

set(SCHWANSTEMS_ENGINE_SOURCES
    src/engine/AudioLoader.h
    src/engine/ModelSpec.cpp
    src/engine/ModelSpec.h
    src/engine/Separation.cpp
    src/engine/Separation.h
    src/engine/Separator.cpp
    src/engine/Separator.h
    src/engine/StemSet.cpp
    src/engine/StemSet.h
    src/engine/StemWorker.cpp
    src/engine/StemWorker.h
    src/engine/Stft.h)

function(schwanstems_configure target)
    target_sources(${target} PRIVATE ${SCHWANSTEMS_ENGINE_SOURCES})
    target_compile_definitions(${target} PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0)
    target_link_libraries(${target}
        PRIVATE
            juce::juce_audio_formats
            juce::juce_cryptography
            juce::juce_dsp
            schwan_onnxruntime
        PUBLIC
            juce::juce_recommended_config_flags)
endfunction()

# --- The plugin ---------------------------------------------------------------
if(SCHWANSTEMS_BUILD_PLUGIN)
    if(APPLE)
        set(SCHWANSTEMS_FORMATS VST3 AU)
    else()
        set(SCHWANSTEMS_FORMATS VST3)
    endif()

    # An instrument, so Live offers its eight stem outputs under "Audio From" on other tracks.
    juce_add_plugin(SchwanStems
        COMPANY_NAME "${SCHWANSTEMS_COMPANY}"
        BUNDLE_ID "com.ynfynytyng.schwanstems"
        PLUGIN_MANUFACTURER_CODE ${SCHWANSTEMS_MANUFACTURER_CODE}
        PLUGIN_CODE Swst
        PRODUCT_NAME "SchwanStems"
        FORMATS ${SCHWANSTEMS_FORMATS}
        IS_SYNTH TRUE
        NEEDS_MIDI_INPUT TRUE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS FALSE
        VST3_CATEGORIES Instrument Sampler
        AU_MAIN_TYPE kAudioUnitType_MusicDevice
        # The manifest step loads the freshly built plugin, which needs ONNX Runtime in place first.
        VST3_AUTO_MANIFEST FALSE
        COPY_PLUGIN_AFTER_BUILD ${SCHWANSTEMS_COPY_AFTER_BUILD})

    schwanstems_configure(SchwanStems)
    target_sources(SchwanStems PRIVATE
        src/PluginProcessor.cpp
        src/PluginProcessor.h
        src/PluginEditor.cpp
        src/PluginEditor.h)
    target_link_libraries(SchwanStems PRIVATE juce::juce_audio_utils)

    # ONNX Runtime travels inside each plugin bundle, in Contents/Frameworks.
    if(APPLE)
        foreach(format IN LISTS SCHWANSTEMS_FORMATS)
            set(format_target SchwanStems_${format})
            target_link_options(${format_target} PRIVATE "-Wl,-rpath,@loader_path/../Frameworks")
            add_custom_command(TARGET ${format_target} PRE_LINK
                COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_CONTENT_DIR:${format_target}>/Frameworks"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SCHWANSTEMS_ONNXRUNTIME_REAL}"
                        "$<TARGET_BUNDLE_CONTENT_DIR:${format_target}>/Frameworks/"
                VERBATIM)
        endforeach()
    endif()
endif()

# Command-line tools find ONNX Runtime where it was fetched to (CMake adds that folder to their
# run path), rather than inside a bundle.
function(schwanstems_console_app target)
    juce_add_console_app(${target} PRODUCT_NAME "${target}")
    schwanstems_configure(${target})
endfunction()

# --- Command-line separator -----------------------------------------------------
schwanstems_console_app(schwanstems-cli)
target_sources(schwanstems-cli PRIVATE tools/Cli.cpp)

# The command-line tool also travels inside each plugin bundle (Contents/Helpers), where it finds
# ONNX Runtime in the bundle's Frameworks folder. It is how the speed test is run.
if(APPLE AND SCHWANSTEMS_BUILD_PLUGIN)
    target_link_options(schwanstems-cli PRIVATE "-Wl,-rpath,@loader_path/../Frameworks")
    foreach(format IN LISTS SCHWANSTEMS_FORMATS)
        set(format_target SchwanStems_${format})
        add_dependencies(${format_target} schwanstems-cli)
        add_custom_command(TARGET ${format_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_CONTENT_DIR:${format_target}>/Helpers"
            COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:schwanstems-cli>"
                    "$<TARGET_BUNDLE_CONTENT_DIR:${format_target}>/Helpers/schwanstems-cli"
            VERBATIM)
    endforeach()
endif()

if(SCHWANSTEMS_BUILD_TESTS)
    schwanstems_console_app(schwanstems_tests)
    target_sources(schwanstems_tests PRIVATE tests/EngineTests.cpp)

    if(SCHWANSTEMS_BUILD_PLUGIN)
        # The plugin's processor and editor, driven without a host.
        schwanstems_console_app(schwanstems_plugin_tests)
        target_sources(schwanstems_plugin_tests PRIVATE
            tests/PluginTests.cpp
            src/PluginProcessor.cpp
            src/PluginEditor.cpp)
        target_link_libraries(schwanstems_plugin_tests PRIVATE juce::juce_audio_utils)
        target_compile_definitions(schwanstems_plugin_tests PRIVATE JUCE_MODAL_LOOPS_PERMITTED=1)
    endif()
endif()
