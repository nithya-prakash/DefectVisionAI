// Image conversion, the Pillow-matching resize and the review decision.
//
// resize_fixture.hpp holds Pillow's own output for a fixed random 13 x 9 image. To regenerate it:
//   src = np.random.default_rng(7).integers(0, 256, size=(9, 13, 3), dtype=np.uint8)
//   Image.fromarray(src).resize((w, h), Image.Resampling.BILINEAR) for (5, 4), (20, 15) and (7, 12)
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "defect_vision_cpp/image.hpp"
#include "resize_fixture.hpp"

using defect_vision_cpp::decide;
using defect_vision_cpp::resize_bilinear;
using defect_vision_cpp::RgbImage;
using defect_vision_cpp::to_rgb;

TEST(ToRgb, KeepsRgb8)
{
  const std::vector<std::uint8_t> data{1, 2, 3, 4, 5, 6};
  const RgbImage rgb = to_rgb(2, 1, "rgb8", 6, data);
  EXPECT_EQ(rgb.width, 2);
  EXPECT_EQ(rgb.height, 1);
  EXPECT_EQ(rgb.pixels, data);
}

TEST(ToRgb, SwapsBgr8)
{
  const RgbImage rgb = to_rgb(1, 1, "bgr8", 3, {10, 20, 30});
  EXPECT_EQ(rgb.pixels, (std::vector<std::uint8_t>{30, 20, 10}));
}

TEST(ToRgb, RepeatsMono8)
{
  const RgbImage rgb = to_rgb(2, 1, "mono8", 2, {7, 9});
  EXPECT_EQ(rgb.pixels, (std::vector<std::uint8_t>{7, 7, 7, 9, 9, 9}));
}

TEST(ToRgb, DropsRowPadding)
{
  // 2 x 2 rgb8 with 2 padding bytes after each 6-byte row.
  const std::vector<std::uint8_t> data{1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0};
  const RgbImage rgb = to_rgb(2, 2, "rgb8", 8, data);
  EXPECT_EQ(rgb.pixels, (std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
}

TEST(ToRgb, RejectsWhatDoesNotAddUp)
{
  EXPECT_THROW(to_rgb(1, 1, "rgba8", 4, {1, 2, 3, 4}), std::invalid_argument);
  EXPECT_THROW(to_rgb(1, 1, "16UC1", 2, {1, 2}), std::invalid_argument);
  EXPECT_THROW(to_rgb(0, 1, "rgb8", 0, {}), std::invalid_argument);
  EXPECT_THROW(to_rgb(2, 1, "rgb8", 5, {1, 2, 3, 4, 5}), std::invalid_argument);  // step < one row
  EXPECT_THROW(to_rgb(1, 2, "rgb8", 3, {1, 2, 3}), std::invalid_argument);  // data shorter than step * height
}

RgbImage fixture_source()
{
  return {resize_fixture::kWidth, resize_fixture::kHeight, resize_fixture::kSource};
}

TEST(ResizeBilinear, MatchesPillowWhenShrinking)
{
  EXPECT_EQ(resize_bilinear(fixture_source(), 5, 4).pixels, resize_fixture::k_down_5x4);
}

TEST(ResizeBilinear, MatchesPillowWhenEnlarging)
{
  EXPECT_EQ(resize_bilinear(fixture_source(), 20, 15).pixels, resize_fixture::k_up_20x15);
}

TEST(ResizeBilinear, MatchesPillowWhenShrinkingOneSideAndEnlargingTheOther)
{
  EXPECT_EQ(resize_bilinear(fixture_source(), 7, 12).pixels, resize_fixture::k_mixed_7x12);
}

TEST(ResizeBilinear, SameSizeIsUnchanged)
{
  const RgbImage out = resize_bilinear(fixture_source(), resize_fixture::kWidth, resize_fixture::kHeight);
  EXPECT_EQ(out.pixels, resize_fixture::kSource);
}

TEST(ResizeBilinear, RejectsEmptyTarget)
{
  EXPECT_THROW(resize_bilinear(fixture_source(), 0, 4), std::invalid_argument);
}

TEST(Decide, TemperatureScaledSoftmax)
{
  // logits / 2 = {1, 0, -1}: softmax top = e / (e + 1 + 1/e)
  const auto d = decide({2.0F, 0.0F, -2.0F}, 2.0, 0.5);
  EXPECT_EQ(d.class_index, 0);
  EXPECT_NEAR(d.confidence, std::exp(1.0) / (std::exp(1.0) + 1.0 + std::exp(-1.0)), 1e-6);
  EXPECT_FALSE(d.needs_review);
}

TEST(Decide, ReviewBelowTheThresholdOnly)
{
  // Two equal-ish classes: confidence just above 0.5.
  EXPECT_TRUE(decide({0.1F, 0.0F}, 1.0, 0.74).needs_review);
  const auto at = decide({0.0F, 0.0F}, 1.0, 0.5);  // exactly 0.5: not below, so not reviewed
  EXPECT_FLOAT_EQ(at.confidence, 0.5F);
  EXPECT_FALSE(at.needs_review);
}

TEST(Decide, HigherTemperatureLowersConfidence)
{
  EXPECT_GT(decide({3.0F, 0.0F}, 1.0, 0.74).confidence, decide({3.0F, 0.0F}, 1.4568, 0.74).confidence);
}

TEST(Decide, StableWithLargeLogits)
{
  const auto d = decide({1000.0F, 0.0F, 999.0F}, 1.0, 0.74);
  EXPECT_EQ(d.class_index, 0);
  EXPECT_NEAR(d.confidence, 1.0 / (1.0 + std::exp(-1.0)), 1e-6);
}

TEST(Decide, RejectsBadInput)
{
  EXPECT_THROW(decide({}, 1.0, 0.74), std::invalid_argument);
  EXPECT_THROW(decide({1.0F, std::numeric_limits<float>::quiet_NaN()}, 1.0, 0.74), std::invalid_argument);
  EXPECT_THROW(decide({1.0F, std::numeric_limits<float>::infinity()}, 1.0, 0.74), std::invalid_argument);
  EXPECT_THROW(decide({1.0F, 0.0F}, 0.0, 0.74), std::invalid_argument);
}
