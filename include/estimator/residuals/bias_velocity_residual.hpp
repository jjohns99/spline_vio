#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "estimator/evaluators/bias_evaluator.h"

namespace estimator
{

// if bias velocities are known, these can be constrained rather than constraining their walk
template <int S>
class BiasVelocityResidual : public ceres::CostFunction
{
private:
  using VectorSd = Eigen::Matrix<double, S, 1>;
  using MatrixSd = Eigen::Matrix<double, S, S>;

public:
  BiasVelocityResidual(double t, MatrixSd sqrt_W, std::shared_ptr<BiasEvaluator<S>> bias_eval) :
    t_{t}, sqrt_W_{sqrt_W}, bias_evaluator_{bias_eval}
  {
    set_num_residuals(S);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < bias_evaluator_->get_num_params(); ++i) param_block_sizes.push_back(S);

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<VectorSd> r(residuals);

    std::vector<MatrixSd> b_vel_jacs;
    VectorSd b_vel = bias_evaluator_->eval_bias_velocity(t_, (jacobians != nullptr) ? &b_vel_jacs : nullptr);

    r = sqrt_W_ * b_vel;

    if(jacobians != nullptr)
    {
      for(int i = 0; i < bias_evaluator_->get_num_params(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, S, S, Eigen::RowMajor>> J(jacobians[i]);
          J = sqrt_W_ * b_vel_jacs[i];
        }
      }
    }

    return true;
  }

private:
  double t_;

  MatrixSd sqrt_W_;

  std::shared_ptr<BiasEvaluator<S>> bias_evaluator_;
};

} // estimator