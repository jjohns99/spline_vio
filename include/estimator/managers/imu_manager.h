#pragma once

#include <vector>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "estimator/managers/imu_measurement.h"
#include "estimator/managers/bias_constraint.h"

namespace estimator
{

class ImuManager
{
public:
  ImuManager();

  void add_measurement(ImuMeasurement const& imu_meas);
  void add_measurements(std::vector<ImuMeasurement> const& imu_meas);

  void add_bias_constraint(BiasConstraint const& bias_constraint);
  void add_bias_constraints(std::vector<BiasConstraint> const& bias_constriants);

  // remove all measurements whose timestamp precedes t and return residual
  // block to delete
  std::vector<ceres::ResidualBlockId> remove_old_measurements(double t);
  std::vector<ceres::ResidualBlockId> remove_old_bias_constraints(double t);

  std::vector<ImuMeasurement>& get_measurements();
  std::vector<BiasConstraint>& get_bias_constraints();

private:
  // this vector is assumed to be in ascending time order
  std::vector<ImuMeasurement> imu_measurements_;
  std::vector<BiasConstraint> bias_constraints_;

};

} // namespace estimator