cmake_minimum_required(VERSION 2.8.3)
project(spline_vio)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE "Release")

set(CMAKE_CXX_FLAGS "-fopenmp")

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  cv_bridge
  image_transport
  message_generation
)
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4.4.0 REQUIRED)
find_package(Ceres REQUIRED)
find_package(yaml-cpp REQUIRED)

set(Boost_USE_STATIC_LIBS OFF) 
set(Boost_USE_MULTITHREADED ON)  
set(Boost_USE_STATIC_RUNTIME OFF)
find_package(Boost 1.45.0 COMPONENTS filesystem REQUIRED)

################################################
## Declare ROS dynamic reconfigure parameters ##
################################################

## To declare and build dynamic reconfigure parameters within this
## package, follow these steps:
## * In the file package.xml:
##   * add a build_depend and a run_depend tag for "dynamic_reconfigure"
## * In this file (CMakeLists.txt):
##   * add "dynamic_reconfigure" to
##     find_package(catkin REQUIRED COMPONENTS ...)
##   * uncomment the "generate_dynamic_reconfigure_options" section below
##     and list every .cfg file to be processed

# Generate dynamic reconfigure parameters in the 'cfg' folder
#generate_dynamic_reconfigure_options(
#
#)

add_message_files(
  DIRECTORY msg
  FILES
  FeatData.msg
  TrackedFeats.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  INCLUDE_DIRS include
  CATKIN_DEPENDS roscpp sensor_msgs geometry_msgs nav_msgs cv_bridge image_transport message_runtime
)

include_directories(include 
  ${catkin_INCLUDE_DIRS} 
  ${EIGEN3_INCLUDE_DIRS} 
  ${CERES_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIRS})

add_executable(feature_tracker
            src/vision/feature_tracker_node.cpp
            src/vision/feature_tracker.cpp
            src/vision/gyro_integrator.cpp)
add_dependencies(feature_tracker ${catkin_EXPORTED_TARGETS})
target_link_libraries(feature_tracker ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_executable(sim
            src/sim/sim.cpp
            src/sim/sim_tracker.cpp
            src/utils/sinusoid.cpp
            src/utils/line.cpp
            src/estimator/managers/feature_manager.cpp
            src/estimator/managers/imu_manager.cpp)
target_link_libraries(sim
  ${CERES_LIBRARIES}
  ${Boost_LIBRARIES}
  ${YAML_CPP_LIBRARIES})