#pragma once

#include <Eigen/Dense>
#include <ceres/ceres.h>

namespace estimator
{

struct ImuMeasurement
{
  double timestamp;
  Eigen::Vector3d gyro;
  Eigen::Vector3d accel;
  ceres::ResidualBlockId resid_block_id;
};

};