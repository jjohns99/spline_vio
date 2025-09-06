#pragma once

#include <ceres/ceres.h>

namespace estimator
{

struct BiasConstraint
{
  double timestamp_i;
  double timestamp_j;

  ceres::ResidualBlockId gyro_resid_block_id;
  ceres::ResidualBlockId accel_resid_block_id;
};

} // namespace estimator