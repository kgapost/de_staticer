cmake_minimum_required(VERSION 3.22)
project(DeStaticer VERSION 0.6.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(engine STATIC Network.cpp Finder.cpp Cleaner.cpp Cleaner96.cpp Fill.cpp)
target_include_directories(engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_executable(try_engine try_engine.cpp)
target_link_libraries(try_engine PRIVATE engine)
add_executable(try_fill try_fill.cpp)
target_link_libraries(try_fill PRIVATE engine)

# JUCE is downloaded, unless you give a folder with -DJUCE_FOLDER=...
set(JUCE_FOLDER "" CACHE PATH "Folder with JUCE 9.0.7")
if(JUCE_FOLDER)
    add_subdirectory(${JUCE_FOLDER} JUCE EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 9.0.7 GIT_SHALLOW ON)
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_plugin(DeStaticer
    PRODUCT_NAME "De-Staticer"
    COMPANY_NAME "de_staticer"
    BUNDLE_ID com.destaticer.destaticer
    PLUGIN_MANUFACTURER_CODE Dstc
    PLUGIN_CODE Dst1
    FORMATS VST3
    VST3_CATEGORIES Fx Restoration)
target_sources(DeStaticer PRIVATE Plugin.cpp)
juce_add_binary_data(weights SOURCES network.bin gentle.bin gentler.bin)
target_compile_definitions(DeStaticer PUBLIC
    JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(DeStaticer
    PRIVATE engine weights juce::juce_audio_utils
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
