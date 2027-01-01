#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "defect_vision_cpp/classifier.hpp"

namespace defect_vision_cpp
{

namespace
{

class OnnxClassifier : public Classifier
{
public:
  OnnxClassifier(const std::string & model_path, int image_size, int threads)
  : env_(ORT_LOGGING_LEVEL_WARNING, "defect_inspector_cpp"),
    session_(nullptr),
    memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
    image_size_(image_size)
  {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, model_path.c_str(), options);

    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
      throw std::runtime_error(model_path + ": expected one input and one output");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
    const Ort::TypeInfo type_info = session_.GetInputTypeInfo(0);  // the shape info below points into it
    const auto info = type_info.GetTensorTypeAndShapeInfo();
    const std::vector<std::int64_t> expected{1, image_size, image_size, 3};
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || info.GetShape() != expected) {
      throw std::runtime_error(
              model_path + ": input must be uint8 (1, " + std::to_string(image_size) + ", " +
              std::to_string(image_size) + ", 3), as scripts/export_onnx.py writes it");
    }
  }

  std::vector<float> logits(const RgbImage & image) override
  {
    if (image.width != image_size_ || image.height != image_size_) {
      throw std::invalid_argument("classifier input must be resized to the model's size first");
    }
    const std::array<std::int64_t, 4> shape{1, image_size_, image_size_, 3};
    // ONNX Runtime does not write to its inputs; the API just takes a non-const pointer.
    auto * data = const_cast<std::uint8_t *>(image.pixels.data());
    Ort::Value input = Ort::Value::CreateTensor<std::uint8_t>(
      memory_, data, image.pixels.size(), shape.data(), shape.size());
    const char * input_names[] = {input_name_.c_str()};
    const char * output_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
    const float * values = outputs.front().GetTensorData<float>();
    const std::size_t count = outputs.front().GetTensorTypeAndShapeInfo().GetElementCount();
    return {values, values + count};
  }

private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_;
  int image_size_;
  std::string input_name_;
  std::string output_name_;
};

}  // namespace

std::unique_ptr<Classifier> make_onnx_classifier(const std::string & model_path, int image_size, int threads)
{
  return std::make_unique<OnnxClassifier>(model_path, image_size, threads);
}

}  // namespace defect_vision_cpp
