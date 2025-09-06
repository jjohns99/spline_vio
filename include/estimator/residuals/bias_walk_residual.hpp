#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "estimator/evaluators/bias_evaluator.h"

namespace estimator
{

template <int S>
class BiasWalkResidual : public ceres::CostFunction
{
private:
  using VectorSd = Eigen::Matrix<double, S, 1>;
  using MatrixSd = Eigen::Matrix<double, S, S>;

public:
  BiasWalkResidual(double t1, double t2, MatrixSd sqrt_W_rate, std::pair<std::vector<int>, std::vector<int>> param_index_overlap, 
      std::shared_ptr<BiasEvaluator<S>> bias_eval) :
    t1_{t1}, t2_{t2}, sqrt_W_{1.0/(t2 - t1) * sqrt_W_rate}, sqrt_W_rate_{sqrt_W_rate}, param_index_overlap_{param_index_overlap}, 
    bias_evaluator_{bias_eval}
  {
    set_num_residuals(S);
    std::vector<int32_t> param_block_sizes;

    // possible for parameters to overlap
    num_bias_params_ = 2 * bias_evaluator_->get_num_params() - param_index_overlap_.first.size();
    for(int i = 0; i < num_bias_params_; ++i) param_block_sizes.push_back(S);

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  void update_t2(double t)
  {
    t2_ = t;
    sqrt_W_ = 1.0/(t2_ - t1_) * sqrt_W_rate_;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<VectorSd> r(residuals);

    std::vector<MatrixSd> b1_jacs, b2_jacs;
    VectorSd b1 = bias_evaluator_->eval_bias(t1_, (jacobians != nullptr) ? &b1_jacs : nullptr);
    VectorSd b2 = bias_evaluator_->eval_bias(t2_, (jacobians != nullptr) ? &b2_jacs : nullptr);

    r = sqrt_W_ * (b2 - b1);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < num_bias_params_; ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, S, S, Eigen::RowMajor>> J(jacobians[i]);

          // initialize overlap index
          int overlap_index = -1;

          // Jacobians for b1 (nonoverlapping and overlapping)
          if(i < bias_evaluator_->get_num_params())
          {
            // determine overlap index
            auto overlap_iterator = std::find(param_index_overlap_.first.begin(), param_index_overlap_.first.end(), i);
            if(overlap_iterator != param_index_overlap_.first.end()) overlap_index = overlap_iterator - param_index_overlap_.first.begin();

            // not overlapping
            if(overlap_index == -1) J = -sqrt_W_ * b1_jacs[i];
            // overlapping
            else J = sqrt_W_ * (-b1_jacs[i] + b2_jacs[param_index_overlap_.second[overlap_index]]);
          }

          // Jacobians for b2 (nonoverlapping only)
          else
          {
            J = sqrt_W_ * b2_jacs[i - bias_evaluator_->get_num_params() + param_index_overlap_.second.size()];
          }
        }
      }
    }

    return true;
  }

private:
  double t1_;
  double t2_;

  MatrixSd sqrt_W_;
  MatrixSd sqrt_W_rate_;

  std::shared_ptr<BiasEvaluator<S>> bias_evaluator_;
  std::pair<std::vector<int>, std::vector<int>> param_index_overlap_;

  int num_bias_params_;

};

} // estimator