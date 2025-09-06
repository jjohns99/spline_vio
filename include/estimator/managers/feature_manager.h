#pragma once

#include <vector>
#include <set>
#include <Eigen/Dense>
#include "ceres/ceres.h"
#include "estimator/managers/frame.h"
#include "estimator/managers/feature.h"

namespace estimator
{

class FeatureManager
{
public:
  FeatureManager(int min_keyframes);

  // input a new frame of measurements, new feature ids and updated feature ids returned
  // in order to add new residuals/parameters to ceres problem
  void update_features(Frame const& frame, std::vector<int>& new_features, std::vector<int>& updated_features);

  // remove measurements tied to the frame being removed. If this is the last frame
  // tied to a feature, delete the feature and its associated memory
  void remove_frame(int frame_id, std::vector<ceres::ResidualBlockId>& residuals_to_delete, std::vector<double*>& parameters_to_delete);

  // get a list of anchor keyframes before frame limit_frame for active features that aren't in the sliding window
  void get_anchor_keyframes(int limit_frame, std::set<int>& anchor_frames);

  std::vector<double*> clear_all_features();

  std::map<int, Feature>& get_features();

private:
  std::map<int, Feature> features_; // map from feature id to feature
  int newest_feature_id_; // feature ids will come in increasing order.
                          // this allows to not have to search through
                          // the whole feature map to determine if an
                          // incoming feature is new

  int minimum_keyframes_for_inclusion_;
};

} // namespace estimator