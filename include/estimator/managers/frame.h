#pragma once

#include <vector>
#include <Eigen/Dense>

namespace estimator
{

struct FeatureTrack
{
  std::vector<std::pair<int, Eigen::Vector2d>> feature_views; // key: frame ID, normalized measurement
};

struct Frame
{
  // ID of the current camera frame
  int frame_id;

  // image timestamp
  double timestamp;

  // list of features in current camera frame. Each feature constains a list of 
  // past keyframe views. This is because new features are only published once they have
  // been viewed in a minimum number of keyframes. Each feature is assumed to have the current 
  // frame ID as its most recent measurement
  std::vector<std::pair<int, FeatureTrack>> features; // key: feature ID, normalized measurement

  // whether this frame is a declared keyframe
  bool new_keyframe = false;
};

} // namespace estimator