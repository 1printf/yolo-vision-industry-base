/**
 * ============================================================
 * YOLO Vision Industry Base — TensorRT Engine Implementation
 * ============================================================
 */

#include "yolov8_trt.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

// ---------------------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------------------
YOLOv8TRT::YOLOv8TRT(const std::string& enginePath, const std::string& precision)
    : m_logger(nvinfer1::ILogger::Severity::kINFO)
{
    loadEngine(enginePath);
    allocateBuffers();
    m_precision = precision;
    std::cout << "[YOLOv8TRT] Engine loaded. Input: " << m_inputW << "x" << m_inputH
              << "  Classes: " << m_numClasses << std::endl;
}

YOLOv8TRT::~YOLOv8TRT() {
    // Free device buffers
    for (auto& buf : m_buffers) {
        if (buf) cudaFree(buf);
    }
    if (m_stream) cudaStreamDestroy(m_stream);
}

// ---------------------------------------------------------------------------
// Engine Loading
// ---------------------------------------------------------------------------
void YOLOv8TRT::loadEngine(const std::string& enginePath) {
    std::ifstream file(enginePath, std::ios::binary);
    if (!file.good()) {
        std::cerr << "[YOLOv8TRT] ERROR: Cannot open engine file: " << enginePath << std::endl;
        throw std::runtime_error("Engine file not found");
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> engineData(size);
    file.read(engineData.data(), size);
    file.close();

    m_runtime.reset(nvinfer1::createInferRuntime(m_logger));
    if (!m_runtime) {
        throw std::runtime_error("Failed to create TensorRT runtime");
    }

    m_engine.reset(m_runtime->deserializeCudaEngine(engineData.data(), size));
    if (!m_engine) {
        throw std::runtime_error("Failed to deserialize CUDA engine");
    }

    m_context.reset(m_engine->createExecutionContext());
    if (!m_context) {
        throw std::runtime_error("Failed to create execution context");
    }

    // --- Discover I/O bindings ---
    int numIO = m_engine->getNbIOTensors();
    for (int i = 0; i < numIO; i++) {
        const char* name = m_engine->getIOTensorName(i);
        auto mode = m_engine->getTensorIOMode(name);
        auto shape = m_engine->getTensorShape(name);
        auto dtype = m_engine->getTensorDataType(name);

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            m_inputIndex = i;
            m_inputW = shape.d[3];
            m_inputH = shape.d[2];
            m_inputC = shape.d[1];
            std::cout << "[YOLOv8TRT] Input: " << name
                      << "  shape=" << shape.d[0] << "x" << shape.d[1]
                      << "x" << shape.d[2] << "x" << shape.d[3] << std::endl;
        } else {
            m_outputIndex = i;
            m_outputSize = std::accumulate(shape.d, shape.d + shape.nbDims,
                                           1, std::multiplies<int>());
            std::cout << "[YOLOv8TRT] Output: " << name
                      << "  elements=" << m_outputSize
                      << "  dims=" << shape.nbDims << std::endl;

            // Infer num_classes from output shape
            // YOLOv8 output: [1, 84, 8400] → 84 = 4 (bbox) + num_classes
            if (shape.nbDims == 3 && shape.d[1] > 4) {
                m_numClasses = shape.d[1] - 4;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Buffer Allocation
// ---------------------------------------------------------------------------
void YOLOv8TRT::allocateBuffers() {
    int numIO = m_engine->getNbIOTensors();
    m_buffers.resize(numIO, nullptr);
    m_bufferSizes.resize(numIO, 0);

    for (int i = 0; i < numIO; i++) {
        const char* name = m_engine->getIOTensorName(i);
        auto shape = m_engine->getTensorShape(name);

        size_t size = 1;
        for (int d = 0; d < shape.nbDims; d++) {
            size *= shape.d[d];
        }
        size *= sizeof(float);  // all YOLO tensors are FP32 or FP16 → FP32 host copy
        m_bufferSizes[i] = size;

        cudaError_t err = cudaMalloc(&m_buffers[i], size);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMalloc failed for tensor " + std::string(name));
        }
    }

    cudaStreamCreate(&m_stream);
}

// ---------------------------------------------------------------------------
// Inference (raw tensor)
// ---------------------------------------------------------------------------
std::vector<float> YOLOv8TRT::infer(const std::vector<float>& input) {
    // Copy input to device
    size_t inputSize = m_bufferSizes[m_inputIndex];
    cudaMemcpyAsync(m_buffers[m_inputIndex], input.data(), inputSize,
                    cudaMemcpyHostToDevice, m_stream);

    // Set tensor addresses (TensorRT 10+ API)
    m_context->setInputTensorAddress(m_engine->getIOTensorName(m_inputIndex),
                                     m_buffers[m_inputIndex]);
    m_context->setOutputTensorAddress(m_engine->getIOTensorName(m_outputIndex),
                                      m_buffers[m_outputIndex]);

    // Execute
    if (!m_context->enqueueV3(m_stream)) {
        std::cerr << "[YOLOv8TRT] ERROR: enqueueV3 failed" << std::endl;
        return {};
    }

    cudaStreamSynchronize(m_stream);

    // Copy output back to host
    size_t outputSize = m_bufferSizes[m_outputIndex];
    std::vector<float> output(m_outputSize / sizeof(float));
    cudaMemcpyAsync(output.data(), m_buffers[m_outputIndex], outputSize,
                    cudaMemcpyDeviceToHost, m_stream);
    cudaStreamSynchronize(m_stream);

    return output;
}

// ---------------------------------------------------------------------------
// End-to-end detection
// ---------------------------------------------------------------------------
std::vector<Detection> YOLOv8TRT::detect(const cv::Mat& image,
                                          float conf_threshold,
                                          float iou_threshold) {
    int orig_w = image.cols;
    int orig_h = image.rows;

    // Preprocess
    std::vector<float> input = preprocess(image);

    // Infer
    std::vector<float> output = infer(input);

    // Postprocess
    return postprocess(output, conf_threshold, iou_threshold, orig_w, orig_h);
}

// ---------------------------------------------------------------------------
// Preprocessing  (YOLOv8 standard: BGR→RGB, /255, resize + pad letterbox)
// ---------------------------------------------------------------------------
std::vector<float> YOLOv8TRT::preprocess(const cv::Mat& image) {
    // Letterbox resize (keep aspect ratio, pad to square)
    int img_w = image.cols;
    int img_h = image.rows;
    float scale = std::min(static_cast<float>(m_inputW) / img_w,
                           static_cast<float>(m_inputH) / img_h);
    int new_w = static_cast<int>(img_w * scale);
    int new_h = static_cast<int>(img_h * scale);

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h));

    // Pad to input size with gray (114, 114, 114)
    int dw = m_inputW - new_w;
    int dh = m_inputH - new_h;
    int top = dh / 2;
    int bottom = dh - top;
    int left = dw / 2;
    int right = dw - left;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // BGR → RGB + normalize to [0,1]
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    // HWC → CHW
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);

    std::vector<float> blob(m_inputC * m_inputH * m_inputW);
    for (int c = 0; c < 3; c++) {
        std::memcpy(blob.data() + c * m_inputH * m_inputW,
                    channels[c].data,
                    m_inputH * m_inputW * sizeof(float));
    }
    return blob;
}

// ---------------------------------------------------------------------------
// Postprocessing  (decode YOLOv8 output → detections → NMS)
// ---------------------------------------------------------------------------
std::vector<Detection> YOLOv8TRT::postprocess(
    const std::vector<float>& output,
    float conf_threshold, float iou_threshold,
    int original_w, int original_h)
{
    // YOLOv8 output format: [1, 4 + num_classes, num_anchors]
    //  channels: [x_center, y_center, width, height, class_0_conf, ..., class_N_conf]
    int num_anchors = m_outputSize / (4 + m_numClasses);
    int stride = 4 + m_numClasses;

    std::vector<Detection> detections;

    for (int i = 0; i < num_anchors; i++) {
        const float* row = output.data() + i * stride;

        float x    = row[0];
        float y    = row[1];
        float w    = row[2];
        float h    = row[3];

        // Find max class confidence
        float max_conf = 0.0f;
        int class_id   = 0;
        for (int c = 0; c < m_numClasses; c++) {
            float conf = row[4 + c];
            if (conf > max_conf) {
                max_conf = conf;
                class_id = c;
            }
        }

        if (max_conf >= conf_threshold) {
            Detection det;
            det.class_id   = class_id;
            det.confidence = max_conf;
            det.box        = cv::Rect_<float>(x, y, w, h);
            detections.push_back(det);
        }
    }

    // NMS
    nms(detections, iou_threshold);

    return detections;
}

// ---------------------------------------------------------------------------
// IoU (center-format)
// ---------------------------------------------------------------------------
float YOLOv8TRT::iou(const Detection& a, const Detection& b) const {
    float ax1 = a.box.x - a.box.width / 2.0f;
    float ay1 = a.box.y - a.box.height / 2.0f;
    float ax2 = a.box.x + a.box.width / 2.0f;
    float ay2 = a.box.y + a.box.height / 2.0f;

    float bx1 = b.box.x - b.box.width / 2.0f;
    float by1 = b.box.y - b.box.height / 2.0f;
    float bx2 = b.box.x + b.box.width / 2.0f;
    float by2 = b.box.y + b.box.height / 2.0f;

    float inter_x1 = std::max(ax1, bx1);
    float inter_y1 = std::max(ay1, by1);
    float inter_x2 = std::min(ax2, bx2);
    float inter_y2 = std::min(ay2, by2);

    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;

    float area_a = (ax2 - ax1) * (ay2 - ay1);
    float area_b = (bx2 - bx1) * (by2 - by1);

    return inter_area / (area_a + area_b - inter_area + 1e-6f);
}

void YOLOv8TRT::nms(std::vector<Detection>& detections, float iou_threshold) const {
    // Sort by confidence descending
    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    std::vector<bool> keep(detections.size(), true);
    for (size_t i = 0; i < detections.size(); i++) {
        if (!keep[i]) continue;
        for (size_t j = i + 1; j < detections.size(); j++) {
            if (!keep[j]) continue;
            if (detections[i].class_id == detections[j].class_id &&
                iou(detections[i], detections[j]) > iou_threshold) {
                keep[j] = false;
            }
        }
    }

    std::vector<Detection> result;
    for (size_t i = 0; i < detections.size(); i++) {
        if (keep[i]) result.push_back(detections[i]);
    }
    detections = std::move(result);
}
