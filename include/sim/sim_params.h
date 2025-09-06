#pragma once

#include <string>
#include <Eigen/Dense>
#include "lie_groups/se3.hpp"

namespace sim
{

void create_random_features(int num_features_per_wall, double wall_height, double wall_width, std::vector<Eigen::Vector3d>& features)
{
  for(int w = 0; w < 4; ++w)
  {
    for(int i = 0; i < num_features_per_wall; ++i)
    {
      Eigen::Array2d wall_pos = 0.5 * (Eigen::Array2d() << wall_width, wall_height).finished() * Eigen::Array2d::Random();

      Eigen::Vector3d feat;
      if(w == 0)
        feat = (Eigen::Vector3d() << wall_width/2.0, wall_pos(0), wall_pos(1)).finished();
      else if(w == 1)
        feat = (Eigen::Vector3d() << -wall_width/2.0, wall_pos(0), wall_pos(1)).finished();
      else if(w == 2)
        feat = (Eigen::Vector3d() << wall_pos(0), wall_width/2.0, wall_pos(1)).finished();
      else
        feat = (Eigen::Vector3d() << wall_pos(0), -wall_width/2.0, wall_pos(1)).finished();
      features.push_back(feat);
    }
  }
}

struct SimParams
{
  // feature parameters
  int num_features_per_wall;
  double wall_height;
  double wall_width;

  // IMU trajectory parameters
  double trajectory_radius;
  double trajectory_period;
  double height_offset;
  double height_amplitude;
  double height_period;
  double roll_amplitude;
  double roll_period;
  double pitch_amplitude;
  double pitch_period;

  // IMU parameters
  double imu_frequency;
  double gyro_stdev;
  double accel_stdev;
  double gyro_walk_stdev;
  double accel_walk_stdev;
  double g;

  // camera parameters
  double camera_frequency;
  double feature_stdev;
  double fx;
  double fy;
  double cx;
  double cy;
  double image_height;
  double image_width;
  int keyframe_frequency;

  // camera-IMU extrinsics
  lie_groups::SE3d T_bc;
  double imu_cam_time_offset;

  // sim parameters
  double sim_end_time;
  double sim_period;

  // logging parameters
  double spline_sample_period;
  bool log_results;
  std::string log_directory;

};

} // namespace sim