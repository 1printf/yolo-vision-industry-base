/**
 * ============================================================
 * YOLO Vision Industry Base — TensorRT Inference CLI
 *
 * Usage:
 *   ./yolo_trt_infer --engine model.engine --image test.jpg
 *   ./yolo_trt_infer --engine model.engine --video input.mp4
 *   ./yolo_trt_infer --engine model.engine --benchmark --iterations 500
 * ============================================================
 */

#include "yolov8_trt.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Argument parser (minimal — no external deps)
// ---------------------------------------------------------------------------
struct Args {
    std::string enginePath;
    std::string imagePath;
    std::string videoPath;
    std::string outputPath = "output.jpg";
    std::string classNamesPath;
    float confThreshold = 0.25f;
    float iouThreshold  = 0.45f;
    bool benchmark       = false;
    int  iterations      = 200;
};

Args parseArgs(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) {
            args.enginePath = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            args.imagePath = argv[++i];
        } else if (arg == "--video" && i + 1 < argc) {
            args.videoPath = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            args.outputPath = argv[++i];
        } else if (arg == "--conf" && i + 1 < argc) {
            args.confThreshold = std::stof(argv[++i]);
        } else if (arg == "--iou" && i + 1 < argc) {
            args.iouThreshold = std::stof(argv[++i]);
        } else if (arg == "--benchmark") {
            args.benchmark = true;
        } else if (arg == "--iterations" && i + 1 < argc) {
            args.iterations = std::stoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout <<
                "Usage: yolo_trt_infer [OPTIONS]\n"
                "  --engine <path>     TensorRT .engine file (required)\n"
                "  --image  <path>     Single image inference\n"
                "  --video  <path>     Video file inference\n"
                "  --output <path>     Output path (default: output.jpg)\n"
                "  --conf   <float>    Confidence threshold (default: 0.25)\n"
                "  --iou    <float>    IoU threshold for NMS (default: 0.45)\n"
                "  --benchmark         Run benchmark mode\n"
                "  --iterations <int>  Benchmark iterations (default: 200)\n"
                "  --help, -h          Show this message\n";
            std::exit(0);
        }
    }
    return args;
}

// ---------------------------------------------------------------------------
// COCO class names (index 0-79)
// ---------------------------------------------------------------------------
const std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
};

// ---------------------------------------------------------------------------
// Visualization
// ---------------------------------------------------------------------------
void drawDetections(cv::Mat& image,
                    const std::vector<Detection>& detections,
                    float conf_threshold) {
    static const std::vector<cv::Scalar> COLORS = {
        {0, 255, 0}, {255, 0, 0}, {0, 0, 255}, {255, 255, 0},
        {255, 0, 255}, {0, 255, 255}, {128, 255, 0}, {255, 128, 0},
    };

    for (const auto& det : detections) {
        if (det.confidence < conf_threshold) continue;

        auto xyxy = det.to_xyxy(image.cols, image.rows);
        cv::Scalar color = COLORS[det.class_id % COLORS.size()];

        cv::rectangle(image, xyxy, color, 2);

        std::string label;
        if (static_cast<size_t>(det.class_id) < COCO_CLASSES.size()) {
            label = COCO_CLASSES[det.class_id];
        } else {
            label = "class_" + std::to_string(det.class_id);
        }
        label += " " + std::to_string(static_cast<int>(det.confidence * 100)) + "%";

        int baseline;
        cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                             0.5, 1, &baseline);
        cv::rectangle(image,
                      cv::Point(xyxy.x, xyxy.y - textSize.height - 4),
                      cv::Point(xyxy.x + textSize.width, xyxy.y),
                      color, cv::FILLED);
        cv::putText(image, label,
                    cv::Point(xyxy.x, xyxy.y - 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(255, 255, 255), 1);
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    Args args = parseArgs(argc, argv);

    if (args.enginePath.empty()) {
        std::cerr << "ERROR: --engine is required. Use --help for usage." << std::endl;
        return 1;
    }

    try {
        YOLOv8TRT detector(args.enginePath, "fp16");

        // --- Benchmark mode ---
        if (args.benchmark) {
            std::cout << "\n=== Benchmark Mode ===\n";
            std::cout << "  Engine: " << args.enginePath << std::endl;
            std::cout << "  Input:  " << detector.inputWidth() << "x"
                      << detector.inputHeight() << std::endl;
            std::cout << "  Classes: " << detector.numClasses() << std::endl;

            // Dummy image
            cv::Mat dummy(detector.inputHeight(), detector.inputWidth(),
                          CV_8UC3, cv::Scalar(114, 114, 114));

            // Warmup
            std::cout << "  Warmup: 50 iterations..." << std::flush;
            for (int i = 0; i < 50; i++) {
                detector.detect(dummy, args.confThreshold, args.iouThreshold);
            }
            std::cout << " done.\n";

            // Benchmark
            std::cout << "  Benchmark: " << args.iterations << " iterations..." << std::flush;
            std::vector<double> times;
            times.reserve(args.iterations);

            for (int i = 0; i < args.iterations; i++) {
                auto t0 = std::chrono::high_resolution_clock::now();
                detector.detect(dummy, args.confThreshold, args.iouThreshold);
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                times.push_back(ms);
            }
            std::cout << " done.\n\n";

            std::sort(times.begin(), times.end());
            double sum = std::accumulate(times.begin(), times.end(), 0.0);
            double mean = sum / times.size();
            double median = times[times.size() / 2];
            double min_t = times.front();
            double max_t = times.back();
            double fps = 1000.0 / mean;

            std::cout << "=== Results (" << args.iterations << " iters) ===\n";
            std::cout << "  Latency (ms):\n";
            std::cout << "    Mean:   " << mean << "\n";
            std::cout << "    Median: " << median << "\n";
            std::cout << "    Min:    " << min_t << "\n";
            std::cout << "    Max:    " << max_t << "\n";
            std::cout << "  FPS:       " << fps << "\n";
            std::cout << "==============================\n";
            return 0;
        }

        // --- Image inference ---
        if (!args.imagePath.empty()) {
            std::cout << "Loading image: " << args.imagePath << std::endl;
            cv::Mat image = cv::imread(args.imagePath);
            if (image.empty()) {
                std::cerr << "ERROR: Cannot read image: " << args.imagePath << std::endl;
                return 1;
            }

            auto t0 = std::chrono::high_resolution_clock::now();
            auto detections = detector.detect(image, args.confThreshold, args.iouThreshold);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::cout << "Detected " << detections.size() << " objects in "
                      << ms << " ms" << std::endl;

            for (const auto& det : detections) {
                std::string name;
                if (static_cast<size_t>(det.class_id) < COCO_CLASSES.size())
                    name = COCO_CLASSES[det.class_id];
                else
                    name = "class_" + std::to_string(det.class_id);

                auto xyxy = det.to_xyxy(image.cols, image.rows);
                std::cout << "  " << name << "  conf=" << det.confidence
                          << "  box=[" << xyxy.x << "," << xyxy.y
                          << "," << xyxy.width << "," << xyxy.height << "]"
                          << std::endl;
            }

            drawDetections(image, detections, args.confThreshold);
            cv::imwrite(args.outputPath, image);
            std::cout << "Saved: " << args.outputPath << std::endl;
        }

        // --- Video inference (simplified) ---
        if (!args.videoPath.empty()) {
            cv::VideoCapture cap(args.videoPath);
            if (!cap.isOpened()) {
                std::cerr << "ERROR: Cannot open video: " << args.videoPath << std::endl;
                return 1;
            }

            int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
            double total_ms = 0;
            int frame_count = 0;

            cv::Mat frame;
            while (cap.read(frame)) {
                auto t0 = std::chrono::high_resolution_clock::now();
                auto detections = detector.detect(frame, args.confThreshold, args.iouThreshold);
                auto t1 = std::chrono::high_resolution_clock::now();
                total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                frame_count++;

                drawDetections(frame, detections, args.confThreshold);
                cv::imshow("YOLO TensorRT", frame);
                if (cv::waitKey(1) == 'q') break;
            }
            cap.release();

            if (frame_count > 0) {
                double avg_ms = total_ms / frame_count;
                std::cout << "\nVideo complete: " << frame_count << " frames"
                          << "  avg latency: " << avg_ms << " ms"
                          << "  fps: " << (1000.0 / avg_ms) << std::endl;
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
