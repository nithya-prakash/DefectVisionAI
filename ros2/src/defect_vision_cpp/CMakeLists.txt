cmake_minimum_required(VERSION 3.18)
project(defect_vision_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(defect_vision_interfaces REQUIRED)

# ONNX Runtime's prebuilt C++ release; ros2/Dockerfile unpacks it to /opt/onnxruntime.
set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "folder of the ONNX Runtime release")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

# Everything but main(), so the tests link the same code the node runs.
add_library(defect_vision_core STATIC src/image.cpp src/onnx_classifier.cpp src/inspector_node.cpp)
set_target_properties(defect_vision_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(defect_vision_core PUBLIC include)
target_include_directories(defect_vision_core SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(defect_vision_core
  PUBLIC rclcpp::rclcpp ${sensor_msgs_TARGETS} ${defect_vision_interfaces_TARGETS}
  PRIVATE "${ONNXRUNTIME_LIBRARY}")

add_executable(inspector src/main.cpp)
target_link_libraries(inspector defect_vision_core)
set_target_properties(inspector PROPERTIES INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib")

install(TARGETS inspector DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_image test/test_image.cpp)
  target_link_libraries(test_image defect_vision_core)
  ament_add_gtest(test_node test/test_node.cpp TIMEOUT 120)
  target_link_libraries(test_node defect_vision_core)
endif()

ament_package()
