// The classifier behind the node: an interface, so the node tests can use a stand-in without a model file.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "defect_vision_cpp/image.hpp"

namespace defect_vision_cpp
{

class Classifier
{
public:
  virtual ~Classifier() = default;
  // One RGB image of the model's input size -> one raw logit per class.
  virtual std::vector<float> logits(const RgbImage & image) = 0;
};

// The exported model (scripts/export_onnx.py) run with ONNX Runtime on the CPU. The graph normalizes the image
// itself; the caller resizes it first. Throws at construction if the file is missing or is not a model with one
// uint8 (1, size, size, 3) input.
std::unique_ptr<Classifier> make_onnx_classifier(const std::string & model_path, int image_size, int threads);

}  // namespace defect_vision_cpp
