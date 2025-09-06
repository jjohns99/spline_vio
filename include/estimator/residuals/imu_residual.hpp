#pragma once

#include <vector>
#include <memory>

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "estimator/evaluators/state_evaluator.h"
#include "estimator/evaluators/bias_evaluator.h"

namespace estimator
{

template <int S>
class ImuResidual : public ceres::CostFunction
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  ImuResidual(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<StateEvaluator<S>> state_eval, 
      std::shared_ptr<BiasEvaluator<3>> gyro_bias_eval, std::shared_ptr<BiasEvaluator<3>> accel_bias_eval) :
    z_imu_{z_imu}, t_{t}, g_{g}, sqrt_W_{sqrt_W}, state_evaluator_{state_eval}, gyro_bias_evaluator_{gyro_bias_eval}, 
    accel_bias_evaluator_{accel_bias_eval}, num_state_params_{state_evaluator_->get_num_params()}, 
    num_gyro_bias_params_{gyro_bias_evaluator_->get_num_params()}, num_accel_bias_params_{accel_bias_evaluator_->get_num_params()}
  {
    set_num_residuals(6);
    std::vector<int32_t> param_block_sizes;

    for(int i = 0; i < num_state_params_; ++i) param_block_sizes.push_back(S);
    for(int i = 0; i < num_gyro_bias_params_; ++i) param_block_sizes.push_back(3);
    for(int i = 0; i < num_accel_bias_params_; ++i) param_block_sizes.push_back(3);

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Vector6d> r{residuals};

    std::vector<Eigen::Matrix<double, 3, S>> omega_jacs, acc_jacs, rot_jacs;
    Eigen::Vector3d omega = state_evaluator_->eval_angvel(t_, (jacobians != nullptr) ? &omega_jacs : nullptr);
    Eigen::Vector3d acc = state_evaluator_->eval_acc(t_, (jacobians != nullptr) ? &acc_jacs : nullptr);
    lie_groups::SO3d R_ib = state_evaluator_->eval_rotation(t_, (jacobians != nullptr) ? &rot_jacs : nullptr);

    std::vector<Eigen::Matrix<double, 3, 3>> gyro_bias_jacs, accel_bias_jacs;
    Eigen::Vector3d gyro_bias = gyro_bias_evaluator_->eval_bias(t_, (jacobians != nullptr) ? &gyro_bias_jacs : nullptr);
    Eigen::Vector3d accel_bias = accel_bias_evaluator_->eval_bias(t_, (jacobians != nullptr) ? &accel_bias_jacs : nullptr);

    Eigen::Vector3d gyro_meas = omega + gyro_bias;
    Eigen::Vector3d accel_meas = acc - g_ * R_ib.matrix().col(2) + accel_bias;

    r = sqrt_W_ * ((Vector6d() << gyro_meas, accel_meas).finished() - z_imu_);

    if(jacobians != nullptr)
    {
      Eigen::Matrix3d dza_dR = g_ * lie_groups::SO3d::hat(R_ib.matrix().col(2));
      for(int i = 0; i < num_state_params_; ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, S, Eigen::RowMajor>> J(jacobians[i]);
          J.template block<3,S>(0,0) = sqrt_W_.block<3,3>(0,0) * omega_jacs[i];
          J.template block<3,S>(3,0) = sqrt_W_.block<3,3>(3,3) * (dza_dR * rot_jacs[i] + acc_jacs[i]);
        }
      }

      for(int i = 0; i < num_gyro_bias_params_; ++i)
      {
        if(jacobians[i + num_state_params_] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gb(jacobians[i + num_state_params_]);
          J_gb.setZero();
          J_gb.block<3,3>(0,0) = sqrt_W_.block<3,3>(0,0) * gyro_bias_jacs[i];
        }
      }

      for(int i = 0; i < num_accel_bias_params_; ++i)
      {
        if(jacobians[i + num_state_params_ + num_gyro_bias_params_] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_ab(jacobians[i + num_state_params_ + num_gyro_bias_params_]);
          J_ab.setZero();
          J_ab.block<3,3>(3,0) = sqrt_W_.block<3,3>(3,3) * accel_bias_jacs[i];
        }
      }
    }

    return true;
  }

private:
  Vector6d z_imu_;
  double t_;
  double g_;
  Matrix6d sqrt_W_;

  std::shared_ptr<StateEvaluator<S>> state_evaluator_;
  std::shared_ptr<BiasEvaluator<3>> gyro_bias_evaluator_;
  std::shared_ptr<BiasEvaluator<3>> accel_bias_evaluator_;

  int num_state_params_;
  int num_gyro_bias_params_;
  int num_accel_bias_params_;
};

} // namespace estimator