// The real node in one process with a stand-in classifier (CI has no trained model): frames in, results out.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "defect_vision_cpp/classifier.hpp"
#include "defect_vision_cpp/inspector_node.hpp"
#include "defect_vision_interfaces/msg/inspection_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

using defect_vision_cpp::Classifier;
using defect_vision_cpp::InspectorNode;
using defect_vision_cpp::RgbImage;
using defect_vision_interfaces::msg::InspectionResult;
using namespace std::chrono_literals;

namespace
{

struct StandIn : Classifier
{
  std::vector<float> answer{2.0F, 0.0F};
  bool fail = false;
  std::vector<std::pair<int, int>> * sizes_seen = nullptr;

  std::vector<float> logits(const RgbImage & image) override
  {
    if (sizes_seen != nullptr) {
      sizes_seen->emplace_back(image.width, image.height);
    }
    if (fail) {
      throw std::runtime_error("model exploded");
    }
    return answer;
  }
};

sensor_msgs::msg::Image frame(int sec, const std::string & frame_id, const std::string & encoding = "rgb8")
{
  sensor_msgs::msg::Image msg;
  msg.header.stamp.sec = sec;
  msg.header.stamp.nanosec = 500;
  msg.header.frame_id = frame_id;
  msg.width = 40;
  msg.height = 30;
  msg.encoding = encoding;
  msg.step = msg.width * 3;
  msg.data.assign(static_cast<std::size_t>(msg.step) * msg.height, 128);
  return msg;
}

class InspectorNodeTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  // Starts the node on its own topics, plus a camera publisher and a result subscriber.
  void start(std::unique_ptr<Classifier> classifier, std::vector<rclcpp::Parameter> extra = {})
  {
    const std::string suffix = std::to_string(++count_);
    in_topic_ = "/test_camera_" + suffix;
    out_topic_ = "/test_result_" + suffix;
    std::vector<rclcpp::Parameter> params{
      {"input_topic", in_topic_}, {"output_topic", out_topic_},
      {"class_names", std::vector<std::string>{"good", "scratch"}}, {"temperature", 1.0},
      {"confidence_threshold", 0.74}, {"image_size", 8}, {"model_version", "stand-in"}};
    params.insert(params.end(), extra.begin(), extra.end());
    node_ = std::make_shared<InspectorNode>(rclcpp::NodeOptions().parameter_overrides(params), std::move(classifier));
    helper_ = std::make_shared<rclcpp::Node>("test_helper_" + suffix);
    camera_ = helper_->create_publisher<sensor_msgs::msg::Image>(in_topic_, rclcpp::QoS(10).reliable());
    results_sub_ = helper_->create_subscription<InspectionResult>(
      out_topic_, 10, [this](const InspectionResult::SharedPtr msg) {results_.push_back(*msg);});
    executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
    executor_->add_node(node_);
    executor_->add_node(helper_);
    ASSERT_TRUE(spin_until([this] {
        return camera_->get_subscription_count() > 0 && results_sub_->get_publisher_count() > 0;
      })) << "the node and the test never discovered each other";
  }

  bool spin_until(const std::function<bool()> & done, std::chrono::seconds timeout = 10s)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done()) {
      if (std::chrono::steady_clock::now() > deadline) {
        return false;
      }
      executor_->spin_once(20ms);
    }
    return true;
  }

  void TearDown() override
  {
    executor_.reset();
    node_.reset();
    helper_.reset();
  }

  static inline int count_ = 0;
  std::string in_topic_, out_topic_;
  std::shared_ptr<InspectorNode> node_;
  std::shared_ptr<rclcpp::Node> helper_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_;
  rclcpp::Subscription<InspectionResult>::SharedPtr results_sub_;
  std::vector<InspectionResult> results_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
};

TEST_F(InspectorNodeTest, EveryFrameGetsOneResultWithItsOwnHeader)
{
  std::vector<std::pair<int, int>> sizes;
  auto stand_in = std::make_unique<StandIn>();
  stand_in->sizes_seen = &sizes;
  start(std::move(stand_in));
  for (int i = 1; i <= 3; ++i) {
    camera_->publish(frame(i, "cam_" + std::to_string(i)));
  }
  ASSERT_TRUE(spin_until([this] {return results_.size() == 3;}));
  spin_until([] {return false;}, 1s);  // nothing extra arrives
  ASSERT_EQ(results_.size(), 3U);
  for (int i = 0; i < 3; ++i) {
    const auto & r = results_[i];
    EXPECT_EQ(r.header.stamp.sec, i + 1);
    EXPECT_EQ(r.header.stamp.nanosec, 500U);
    EXPECT_EQ(r.header.frame_id, "cam_" + std::to_string(i + 1));
    EXPECT_EQ(r.predicted_class, "good");
    EXPECT_NEAR(r.confidence, 1.0 / (1.0 + std::exp(-2.0)), 1e-6);  // 0.88: above 0.74
    EXPECT_FALSE(r.needs_human_review);
    EXPECT_TRUE(std::isnan(r.anomaly_score));
    EXPECT_EQ(r.model_version, "stand-in");
    EXPECT_EQ(r.error, "");
    EXPECT_GE(r.processing_ms, 0.0F);
  }
  // The classifier always got the image resized to image_size.
  EXPECT_EQ(sizes, (std::vector<std::pair<int, int>>(3, {8, 8})));
  EXPECT_EQ(node_->frames_inspected(), 3U);
}

TEST_F(InspectorNodeTest, LowConfidenceGoesToReview)
{
  auto stand_in = std::make_unique<StandIn>();
  stand_in->answer = {0.2F, 0.0F};  // 0.55
  start(std::move(stand_in));
  camera_->publish(frame(1, "cam"));
  ASSERT_TRUE(spin_until([this] {return results_.size() == 1;}));
  EXPECT_EQ(results_[0].predicted_class, "good");
  EXPECT_TRUE(results_[0].needs_human_review);
}

TEST_F(InspectorNodeTest, BrokenFrameIsSentToReviewAndTheNodeKeepsGoing)
{
  start(std::make_unique<StandIn>());
  camera_->publish(frame(1, "cam", "rgba8"));
  camera_->publish(frame(2, "cam"));
  ASSERT_TRUE(spin_until([this] {return results_.size() == 2;}));
  EXPECT_EQ(results_[0].header.stamp.sec, 1);
  EXPECT_EQ(results_[0].predicted_class, "");
  EXPECT_TRUE(std::isnan(results_[0].confidence));
  EXPECT_TRUE(results_[0].needs_human_review);
  EXPECT_NE(results_[0].error.find("unsupported encoding"), std::string::npos);
  EXPECT_EQ(results_[1].predicted_class, "good");
  EXPECT_EQ(results_[1].error, "");
  EXPECT_EQ(node_->frames_failed(), 1U);
  EXPECT_EQ(node_->frames_inspected(), 1U);
}

TEST_F(InspectorNodeTest, ModelErrorIsSentToReview)
{
  auto stand_in = std::make_unique<StandIn>();
  stand_in->fail = true;
  start(std::move(stand_in));
  camera_->publish(frame(1, "cam"));
  ASSERT_TRUE(spin_until([this] {return results_.size() == 1;}));
  EXPECT_TRUE(results_[0].needs_human_review);
  EXPECT_EQ(results_[0].error, "model exploded");
}

TEST_F(InspectorNodeTest, WrongNumberOfLogitsIsSentToReview)
{
  auto stand_in = std::make_unique<StandIn>();
  stand_in->answer = {1.0F, 0.0F, 0.0F};  // three logits, two class names
  start(std::move(stand_in));
  camera_->publish(frame(1, "cam"));
  ASSERT_TRUE(spin_until([this] {return results_.size() == 1;}));
  EXPECT_TRUE(results_[0].needs_human_review);
  EXPECT_EQ(results_[0].predicted_class, "");
  EXPECT_NE(results_[0].error.find("3 logits for 2 classes"), std::string::npos);
}

TEST_F(InspectorNodeTest, RefusesToStartWithoutTheModelParameters)
{
  EXPECT_THROW(
    {InspectorNode node(rclcpp::NodeOptions(), std::make_unique<StandIn>());}, std::invalid_argument);
}

TEST_F(InspectorNodeTest, RefusesToStartWithoutTheModelFile)
{
  // No stand-in: the node loads model_path with ONNX Runtime, which fails loudly instead of inspecting nothing.
  const auto options = rclcpp::NodeOptions().parameter_overrides(
    {{"class_names", std::vector<std::string>{"good"}}, {"temperature", 1.0},
      {"confidence_threshold", 0.74}, {"image_size", 8}, {"model_path", "/nonexistent/model.onnx"}});
  EXPECT_ANY_THROW({InspectorNode node(options);});
}

}  // namespace
