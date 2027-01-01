#include "defect_vision_cpp/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace defect_vision_cpp
{

namespace
{

int channels_for(const std::string & encoding)
{
  if (encoding == "rgb8" || encoding == "bgr8") {
    return 3;
  }
  if (encoding == "mono8") {
    return 1;
  }
  throw std::invalid_argument(
          "unsupported encoding '" + encoding + "'; supported: rgb8, bgr8, mono8");
}

// Pillow's resampling (libImaging/Resample.c), reduced to what an 8-bit RGB BILINEAR resize needs.
constexpr int kPrecisionBits = 32 - 8 - 2;

double triangle(double x)
{
  x = std::fabs(x);
  return x < 1.0 ? 1.0 - x : 0.0;
}

struct Coefficients
{
  int ksize = 0;
  std::vector<int> bounds;   // per output pixel: first input index, number of inputs
  std::vector<int> weights;  // per output pixel: ksize fixed-point weights
};

Coefficients precompute(int in_size, int out_size)
{
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = 1.0 * filterscale;  // the triangle filter's support is 1
  Coefficients c;
  c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.bounds.resize(static_cast<std::size_t>(out_size) * 2);
  c.weights.assign(static_cast<std::size_t>(out_size) * c.ksize, 0);
  std::vector<double> k(c.ksize);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);  // truncates, as in Pillow
    xmin = std::max(xmin, 0);
    int xmax = static_cast<int>(center + support + 0.5);
    xmax = std::min(xmax, in_size) - xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      k[x] = triangle((x + xmin - center + 0.5) * ss);
      ww += k[x];
    }
    for (int x = 0; x < xmax; ++x) {
      const double w = ww != 0.0 ? k[x] / ww : k[x];
      c.weights[static_cast<std::size_t>(xx) * c.ksize + x] =
        static_cast<int>(w < 0 ? -0.5 + w * (1 << kPrecisionBits) : 0.5 + w * (1 << kPrecisionBits));
    }
    c.bounds[xx * 2] = xmin;
    c.bounds[xx * 2 + 1] = xmax;
  }
  return c;
}

std::uint8_t clip8(std::int64_t value)
{
  return static_cast<std::uint8_t>(std::clamp<std::int64_t>(value >> kPrecisionBits, 0, 255));
}

RgbImage resize_horizontal(const RgbImage & in, int out_width)
{
  const Coefficients c = precompute(in.width, out_width);
  RgbImage out{out_width, in.height, std::vector<std::uint8_t>(
      static_cast<std::size_t>(out_width) * in.height * 3)};
  for (int y = 0; y < in.height; ++y) {
    const std::uint8_t * row = &in.pixels[static_cast<std::size_t>(y) * in.width * 3];
    for (int xx = 0; xx < out_width; ++xx) {
      const int xmin = c.bounds[xx * 2];
      const int xmax = c.bounds[xx * 2 + 1];
      const int * k = &c.weights[static_cast<std::size_t>(xx) * c.ksize];
      for (int ch = 0; ch < 3; ++ch) {
        std::int64_t ss = 1 << (kPrecisionBits - 1);
        for (int x = 0; x < xmax; ++x) {
          ss += static_cast<std::int64_t>(row[(x + xmin) * 3 + ch]) * k[x];
        }
        out.pixels[(static_cast<std::size_t>(y) * out_width + xx) * 3 + ch] = clip8(ss);
      }
    }
  }
  return out;
}

RgbImage resize_vertical(const RgbImage & in, int out_height)
{
  const Coefficients c = precompute(in.height, out_height);
  RgbImage out{in.width, out_height, std::vector<std::uint8_t>(
      static_cast<std::size_t>(in.width) * out_height * 3)};
  for (int yy = 0; yy < out_height; ++yy) {
    const int ymin = c.bounds[yy * 2];
    const int ymax = c.bounds[yy * 2 + 1];
    const int * k = &c.weights[static_cast<std::size_t>(yy) * c.ksize];
    for (int x = 0; x < in.width * 3; ++x) {
      std::int64_t ss = 1 << (kPrecisionBits - 1);
      for (int y = 0; y < ymax; ++y) {
        ss += static_cast<std::int64_t>(
          in.pixels[static_cast<std::size_t>(y + ymin) * in.width * 3 + x]) * k[y];
      }
      out.pixels[static_cast<std::size_t>(yy) * in.width * 3 + x] = clip8(ss);
    }
  }
  return out;
}

}  // namespace

RgbImage to_rgb(
  std::uint32_t width, std::uint32_t height, const std::string & encoding, std::uint32_t step,
  const std::vector<std::uint8_t> & data)
{
  const int channels = channels_for(encoding);
  if (width == 0 || height == 0) {
    throw std::invalid_argument(
            "empty image (" + std::to_string(width) + "x" + std::to_string(height) + ")");
  }
  const std::size_t row_bytes = static_cast<std::size_t>(width) * channels;
  if (step < row_bytes) {
    throw std::invalid_argument(
            "step " + std::to_string(step) + " is shorter than one row (" +
            std::to_string(row_bytes) + " bytes)");
  }
  const std::size_t expected = static_cast<std::size_t>(step) * height;
  if (data.size() != expected) {
    throw std::invalid_argument(
            "data has " + std::to_string(data.size()) + " bytes, expected step * height = " +
            std::to_string(expected));
  }
  RgbImage out{static_cast<int>(width), static_cast<int>(height),
    std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 3)};
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::uint8_t * src = &data[static_cast<std::size_t>(y) * step];
    std::uint8_t * dst = &out.pixels[static_cast<std::size_t>(y) * width * 3];
    for (std::uint32_t x = 0; x < width; ++x) {
      if (channels == 1) {
        dst[x * 3] = dst[x * 3 + 1] = dst[x * 3 + 2] = src[x];
      } else if (encoding == "bgr8") {
        dst[x * 3] = src[x * 3 + 2];
        dst[x * 3 + 1] = src[x * 3 + 1];
        dst[x * 3 + 2] = src[x * 3];
      } else {
        std::copy_n(src + x * 3, 3, dst + x * 3);
      }
    }
  }
  return out;
}

RgbImage resize_bilinear(const RgbImage & image, int out_width, int out_height)
{
  if (out_width <= 0 || out_height <= 0) {
    throw std::invalid_argument("resize target must be at least 1 x 1");
  }
  RgbImage out = image;
  if (out_width != image.width) {
    out = resize_horizontal(out, out_width);
  }
  if (out_height != image.height) {
    out = resize_vertical(out, out_height);
  }
  return out;
}

Decision decide(const std::vector<float> & logits, double temperature, double confidence_threshold)
{
  if (logits.empty()) {
    throw std::invalid_argument("the model returned no logits");
  }
  if (!(temperature > 0.0)) {
    throw std::invalid_argument("temperature must be > 0");
  }
  double top = -INFINITY;
  int best = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) {
      throw std::invalid_argument("the model returned a non-finite logit");
    }
    if (logits[i] / temperature > top) {
      top = logits[i] / temperature;
      best = static_cast<int>(i);
    }
  }
  double sum = 0.0;
  for (float logit : logits) {
    sum += std::exp(logit / temperature - top);
  }
  Decision decision;
  decision.class_index = best;
  decision.confidence = static_cast<float>(1.0 / sum);  // exp(top - top) / sum
  decision.needs_review = decision.confidence < confidence_threshold;
  return decision;
}

}  // namespace defect_vision_cpp
