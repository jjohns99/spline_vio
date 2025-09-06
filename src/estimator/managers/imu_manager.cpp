#include "estimator/managers/imu_manager.h"

namespace estimator
{

ImuManager::ImuManager()
{}

void ImuManager::add_measurement(ImuMeasurement const& imu_meas)
{
  // this assumes that imu_meas is newer than all measurements in imu_measurements_
  imu_measurements_.push_back(imu_meas);
}

void ImuManager::add_measurements(std::vector<ImuMeasurement> const& imu_meas)
{
  // this assumes that imu_meas is in ascending time order
  for(auto const& meas : imu_meas)
    imu_measurements_.push_back(meas);
}

void ImuManager::add_bias_constraint(BiasConstraint const& bias_constraint)
{
  bias_constraints_.push_back(bias_constraint);
}

void ImuManager::add_bias_constraints(std::vector<BiasConstraint> const& bias_constraints)
{
  for(auto const& constraint : bias_constraints)
    bias_constraints_.push_back(constraint);
}

std::vector<ceres::ResidualBlockId> ImuManager::remove_old_measurements(double t)
{
  std::vector<ceres::ResidualBlockId> residuals_to_delete;
  while(!imu_measurements_.empty() && imu_measurements_[0].timestamp < t)
  {
    residuals_to_delete.push_back(imu_measurements_[0].resid_block_id);
    imu_measurements_.erase(imu_measurements_.begin());
  }

  return residuals_to_delete;
}

std::vector<ceres::ResidualBlockId> ImuManager::remove_old_bias_constraints(double t)
{
  std::vector<ceres::ResidualBlockId> residuals_to_delete;
  while(!bias_constraints_.empty() && bias_constraints_[0].timestamp_i < t)
  {
    residuals_to_delete.push_back(bias_constraints_[0].gyro_resid_block_id);
    residuals_to_delete.push_back(bias_constraints_[0].accel_resid_block_id);
    bias_constraints_.erase(bias_constraints_.begin());
  }

  return residuals_to_delete;
}

std::vector<ImuMeasurement>& ImuManager::get_measurements()
{
  return imu_measurements_;
}

std::vector<BiasConstraint>& ImuManager::get_bias_constraints()
{
  return bias_constraints_;
}

} // namespace estimator