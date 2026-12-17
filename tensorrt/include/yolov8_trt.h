/**
 * ============================================================
 * YOLO Vision Industry Base — TensorRT C++ Inference Engine
 * YOLOv8 / YOLO11 Compatible
 * ============================================================
 */

#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------
class Logger : public nvinfer1::ILogger {
public:
    Severity reportableSeverity;
    explicit Logger(Severity severity = Severity::kWARNING)
        : reportableSeverity(severity) {}

    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= reportableSeverity) {
            switch (severity) {
                case Severity::kINTERNAL_ERROR: std::cerr << "[TRT] INTERNAL_ERROR: "; break;
                case Severity::kERROR:          std::cerr << "[TRT] ERROR: ";          break;
                case Severity::kWARNING:        std::cerr << "[TRT] WARNING: ";        break;
                case Severity::kINFO:           std::cout << "[TRT] INFO: ";           break;
                case Severity::kVERBOSE:        std::cout << "[TRT] VERBOSE: ";        break;
            }
            std::cerr << msg << std::endl;
        }
    }
};

// ---------------------------------------------------------------------------
// Detection result
// ---------------------------------------------------------------------------
struct Detection {
    int class_id;
    float confidence;
    cv::Rect_<float> box;  // xywh (center format, normalized 0..1)

    float x() const { return box.x; }
    float y() const { return box.y; }
    float w() const { return box.width; }
    float h() const { return box.height; }

    // Convert to xyxy pixel coords
    cv::Rect to_xyxy(int img_w, int img_h) const {
        float x1 = (box.x - box.width / 2.0f) * img_w;
        float y1 = (box.y - box.height / 2.0f) * img_h;
        float x2 = (box.x + box.width / 2.0f) * img_w;
        float y2 = (box.y + box.height / 2.0f) * img_h;
        return cv::Rect(cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                        cv::Point(static_cast<int>(x2), static_cast<int>(y2)));
    }
};

// ---------------------------------------------------------------------------
// TensorRT YOLO Engine
// ---------------------------------------------------------------------------
class YOLOv8TRT {
public:
    /**
     * @param enginePath  Path to serialized .engine file
     * @param precision   "fp32", "fp16", or "int8"
     */
    YOLOv8TRT(const std::string& enginePath,
              const std::string& precision = "fp16");

    ~YOLOv8TRT();

    // --- Inference ---
    /**
     * Run inference on a preprocessed blob (1,3,H,W float32, NCHW, BGR).
     * Returns raw output tensors (concatenated).
     */
    std::vector<float> infer(const std::vector<float>& input);

    /**
     * Run end-to-end inference on an image: preprocess → infer → postprocess.
     * Returns list of detections.
     */
    std::vector<Detection> detect(const cv::Mat& image,
                                  float conf_threshold = 0.25f,
                                  float iou_threshold = 0.45f);

    // --- Getters ---
    int inputWidth()  const { return m_inputW; }
    int inputHeight() const { return m_inputH; }
    int numClasses()  const { return m_numClasses; }

private:
    // --- Engine lifecycle ---
    void loadEngine(const std::string& enginePath);
    void buildEngineFromONNX(const std::string& onnxPath,
                             const std::string& precision);
    void allocateBuffers();

    // --- Pre / Post ---
    std::vector<float> preprocess(const cv::Mat& image);
    std::vector<Detection> postprocess(
        const std::vector<float>& output,
        float conf_threshold, float iou_threshold,
        int original_w, int original_h);

    float iou(const Detection& a, const Detection& b) const;
    void nms(std::vector<Detection>& detections, float iou_threshold) const;

    // --- Members ---
    Logger m_logger;
    std::unique_ptr<nvinfer1::IRuntime> m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_context;

    // CUDA streams
    cudaStream_t m_stream = nullptr;

    // I/O bindings
    int m_inputIndex  = -1;
    int m_outputIndex = -1;
    std::vector<void*> m_buffers;     // device pointers
    std::vector<size_t> m_bufferSizes;

    // Input / output shapes
    int m_inputW  = 640;
    int m_inputH  = 640;
    int m_inputC  = 3;
    int m_numClasses = 80;
    int m_outputSize = 0;             // total floats in output tensor

    // Precision
    std::string m_precision;
};
