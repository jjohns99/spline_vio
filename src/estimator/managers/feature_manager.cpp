#include "estimator/managers/feature_manager.h"

namespace estimator
{

FeatureManager::FeatureManager(int min_keyframes) : 
  newest_feature_id_{-1}, minimum_keyframes_for_inclusion_{min_keyframes}
{}

void FeatureManager::update_features(Frame const& frame, std::vector<int>& new_features, std::vector<int>& updated_features)
{
  int newest_id = -1;
  for(auto const& feat : frame.features)
  {
    if(feat.first > newest_feature_id_)
    {
      // add new feature
      Feature new_feature;
      new_feature.feature_id = feat.first;
      new_feature.anchor_frame_id = feat.second.feature_views[0].first;
      new_feature.anchor_measurement = feat.second.feature_views[0].second;
      for(int i = 1; i < feat.second.feature_views.size(); ++i) new_feature.views.insert(std::make_pair(feat.second.feature_views[i].first, FeatureView(feat.second.feature_views[i].second)));
      // we still need to create residual blocks, instantiate the parameter data, and set the anchor frame time
      // this will be done by the estimator

      features_.insert(std::make_pair(feat.first, new_feature));
      new_features.push_back(feat.first);

      if(feat.first > newest_id) newest_id = feat.first;
    }
    else
    {
      features_[feat.first].views.insert(std::make_pair(feat.second.feature_views.back().first, FeatureView(feat.second.feature_views.back().second)));
      // still need to create and add residual block. this will be done by the estimator
      
      updated_features.push_back(feat.first);
    }
  }
  if(newest_id > newest_feature_id_) newest_feature_id_ = newest_id;
}

void FeatureManager::remove_frame(int frame_id, std::vector<ceres::ResidualBlockId>& residuals_to_delete, std::vector<double*>& parameters_to_delete)
{
  auto feat_it = features_.begin();
  while(feat_it != features_.end())
  {
    auto view_it = feat_it->second.views.find(frame_id);
    // if the feature was in this frame, delete the measurement
    if(view_it != feat_it->second.views.end())
    {
      residuals_to_delete.push_back(view_it->second.resid_block_id);
      feat_it->second.views.erase(view_it);
    }
    // if feature now has too few views to be included, delete it
    if(feat_it->second.views.size() < minimum_keyframes_for_inclusion_ - 1)
    {
      parameters_to_delete.push_back(feat_it->second.inv_depth);
      // we don't need to add leftover residual blocks to residuals_to_delete
      // because ceres will automatically delete them when it deletes the parameter

      feat_it = features_.erase(feat_it);
    }
    else ++feat_it;
  }
}

void FeatureManager::get_anchor_keyframes(int limit_frame, std::set<int>& anchor_frames)
{
  for(auto const& feat_it : features_)
  {
    if(feat_it.second.anchor_frame_id < limit_frame)
      anchor_frames.insert(feat_it.second.anchor_frame_id);
  }
}

std::vector<double*> FeatureManager::clear_all_features()
{
  std::vector<double*> parameters_to_delete;
  for(auto const& feat_it : features_)
  {
    parameters_to_delete.push_back(feat_it.second.inv_depth);
  }
  features_.clear();
  newest_feature_id_ = -1;

  return parameters_to_delete;
}

std::map<int, Feature>& FeatureManager::get_features()
{
  return features_;
}

} // namespace estimator