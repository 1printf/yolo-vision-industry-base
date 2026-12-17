# ============================================================
# YOLO Vision Industry Base — TensorRT C++ Build Configuration
# Requirements: CUDA 11.8+, TensorRT 8.6+, OpenCV 4.x
# ============================================================

cmake_minimum_required(VERSION 3.18)
project(yolo_trt_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ------------------------------------------------------------------
# Find dependencies
# ------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(CUDA REQUIRED)

# TensorRT — set paths or rely on CMake find
# export TensorRT_ROOT=/path/to/TensorRT-8.6.1.6
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TensorRT_ROOT}/include
          /usr/include/x86_64-linux-gnu
          /usr/local/tensorrt/include
          $ENV{TENSORRT_ROOT}/include)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${TensorRT_ROOT}/lib
          /usr/lib/x86_64-linux-gnu
          /usr/local/tensorrt/lib
          $ENV{TENSORRT_ROOT}/lib)
find_library(TENSORRT_PARSER_LIBRARY nvonnxparser
    HINTS ${TensorRT_ROOT}/lib
          /usr/lib/x86_64-linux-gnu
          /usr/local/tensorrt/lib
          $ENV{TENSORRT_ROOT}/lib)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR
        "TensorRT not found. Set TensorRT_ROOT to the TensorRT installation directory.\n"
        "  Example: cmake -DTensorRT_ROOT=/path/to/TensorRT-8.6.1.6 ..")
endif()

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY}")
message(STATUS "OpenCV version:   ${OpenCV_VERSION}")
message(STATUS "CUDA version:     ${CUDA_VERSION}")

# ------------------------------------------------------------------
# Build target
# ------------------------------------------------------------------
add_executable(yolo_trt_infer
    main.cpp
    src/yolov8_trt.cpp
)

target_include_directories(yolo_trt_infer PRIVATE
    include
    ${TENSORRT_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(yolo_trt_infer
    ${TENSORRT_LIBRARY}
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    cudart
)

# Optional: ONNX parser for building engines from ONNX at runtime
if(TENSORRT_PARSER_LIBRARY)
    target_link_libraries(yolo_trt_infer ${TENSORRT_PARSER_LIBRARY})
    target_compile_definitions(yolo_trt_infer PRIVATE HAS_ONNX_PARSER=1)
endif()

# ------------------------------------------------------------------
# Compiler flags
# ------------------------------------------------------------------
target_compile_options(yolo_trt_infer PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3 -march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

# ------------------------------------------------------------------
# Install
# ------------------------------------------------------------------
install(TARGETS yolo_trt_infer DESTINATION bin)

# ------------------------------------------------------------------
# Print summary
# ------------------------------------------------------------------
message(STATUS "Build target: yolo_trt_infer")
message(STATUS "  -> mkdir build && cd build && cmake .. && make -j$(nproc)")
