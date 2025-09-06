#pragma once

#include <vector>
#include <map>
#include <Eigen/Dense>
#include "estimator/managers/frame.h"

namespace sim
{

struct SimFeature
{
  SimFeature(int id) :
    feat_id(id)
  {}

  int feat_id;
  estimator::FeatureTrack keyframe_views;
};

class SimTracker
{
public:
  SimTracker(int num_keyframes_in_window, int min_keyframes_per_feat, Eigen::Matrix3d K);

  estimator::Frame update(std::vector<std::pair<int, Eigen::Vector2d>> image, int image_id, double timestamp, bool new_keyframe);

private:
  int num_keyframes_in_window_;
  int min_keyframes_per_feat_;
  Eigen::Matrix3d K_inv_;

  int current_feat_id_;
  std::map<int, SimFeature> sim_features_; // map from true id given by sim to feature

  std::vector<int> active_keyframes_;
  std::map<int, bool> previous_frame_feats_; // features that were seen in previous frame.
                                             // bool is set to true if feature is seen in current frame.
                                             // all features with false are deleted
};

} // namespace sim