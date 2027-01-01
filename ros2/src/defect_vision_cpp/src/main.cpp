#include <exception>
#include <iostream>
#include <memory>

#include "defect_vision_cpp/inspector_node.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    auto node = std::make_shared<defect_vision_cpp::InspectorNode>();
    rclcpp::spin(node);  // returns on Ctrl-C; the node logs its frame counts when destroyed
  } catch (const std::exception & error) {
    // A missing model or parameter stops the node at start, before it could publish anything.
    std::cerr << "defect_inspector_cpp: " << error.what() << std::endl;
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
