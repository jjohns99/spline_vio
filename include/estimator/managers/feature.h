#pragma once

#include <map>
#include <ceres/ceres.h>
#include <Eigen/Dense>

namespace estimator
{

struct FeatureView
{
  FeatureView(Eigen::Vector2d meas) : measurement{meas}
  {}
  
  Eigen::Vector2d measurement;
  ceres::ResidualBlockId resid_block_id;
};

struct Feature
{
  int feature_id;
  double* inv_depth = nullptr;
  int anchor_frame_id;
  double anchor_frame_time;
  Eigen::Vector2d anchor_measurement;
  std::map<int, FeatureView> views; // map from frame id to measurement
                                    // (excludes anchor measurement)
};

} // namespace estimator