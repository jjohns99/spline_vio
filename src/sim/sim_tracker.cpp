#include "sim/sim_tracker.h"

namespace sim
{

SimTracker::SimTracker(int num_keyframes_in_window, int min_keyframes_per_feat, Eigen::Matrix3d K) :
  num_keyframes_in_window_{num_keyframes_in_window}, min_keyframes_per_feat_{min_keyframes_per_feat}, 
  K_inv_{K.inverse()}, current_feat_id_{0}
{}

estimator::Frame SimTracker::update(std::vector<std::pair<int, Eigen::Vector2d>> image, int image_id, double timestamp, bool new_keyframe)
{
  estimator::Frame frame_ret;
  frame_ret.frame_id = image_id;
  frame_ret.timestamp = timestamp;
  frame_ret.new_keyframe = new_keyframe;

  int keyframe_to_delete = -1;
  if(new_keyframe) 
  {
    active_keyframes_.push_back(image_id);
    if(active_keyframes_.size() > num_keyframes_in_window_) 
    {
      keyframe_to_delete = active_keyframes_[0];
      active_keyframes_.erase(active_keyframes_.begin());
    }
  }

  std::map<int, bool> current_frame_feats;

  for(auto const& feat : image)
  {
    Eigen::Vector2d norm_pt = (K_inv_ * (Eigen::Vector3d() << feat.second, 1.0).finished()).head<2>();
    current_frame_feats[feat.first] = false;

    auto it = sim_features_.find(feat.first);

    // add new feature if not in sim_features_;
    if(it == sim_features_.end())
      it = sim_features_.insert(std::make_pair(feat.first, SimFeature(current_feat_id_++))).first;

    // add keyframe
    if(new_keyframe)
      it->second.keyframe_views.feature_views.push_back(std::make_pair(image_id, norm_pt));
    if(keyframe_to_delete != -1)
    {
      while(it->second.keyframe_views.feature_views[0].first <= keyframe_to_delete)
        it->second.keyframe_views.feature_views.erase(it->second.keyframe_views.feature_views.begin());
    }

    // if feature has been seen in enough keyframes, include it frame_ret
    if(it->second.keyframe_views.feature_views.size() >= min_keyframes_per_feat_)
    {
      estimator::FeatureTrack track = it->second.keyframe_views;
      if(!new_keyframe) track.feature_views.push_back(std::make_pair(image_id, norm_pt));
      
      frame_ret.features.push_back(std::make_pair(it->second.feat_id, track));
    }

    // set previous frame feature to tracked
    auto prev_it = previous_frame_feats_.find(feat.first);
    if(prev_it != previous_frame_feats_.end()) prev_it->second = true;
  }

  // remove features that are no longer in current frame
  for(auto const& prev_feat : previous_frame_feats_)
  {
    if(!prev_feat.second) sim_features_.erase(sim_features_.find(prev_feat.first));
  }
  
  previous_frame_feats_ = current_frame_feats;
  return frame_ret;
}

} // namespace sim