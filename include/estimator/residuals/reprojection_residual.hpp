#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "estimator/evaluators/state_evaluator.h"

namespace estimator
{

template <int S>
class ReprojectionResidual : public ceres::CostFunction
{
private:

public:
  ReprojectionResidual(Eigen::Vector2d u_i, Eigen::Vector2d u_j, int ind_i, int ind_j, lie_groups::SE3d T_bc, Eigen::Matrix2d sqrt_W,
      std::pair<std::vector<int>, std::vector<int>> param_index_overlap, std::shared_ptr<StateEvaluator<S>> state_eval) :
    u_i_{u_i}, u_j_{u_j}, ind_i_{ind_i}, ind_j_{ind_j}, param_index_overlap_{param_index_overlap},
    T_bc_{T_bc}, sqrt_W_{sqrt_W}, state_evaluator_{state_eval}
  {
    set_num_residuals(2);
    std::vector<int32_t> param_block_sizes;

    // possible for parameters to overlap
    num_state_params_ = 2 * state_evaluator_->get_num_params() - param_index_overlap_.first.size();
    for(int i = 0; i < num_state_params_; ++i) param_block_sizes.push_back(S);
    param_block_sizes.push_back(1); // feature inverse depth

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Eigen::Vector2d> r(residuals);
    double lambda_i = parameters[num_state_params_][0];

    std::vector<Eigen::Matrix<double, 6, S>> Ti_jacs, Tj_jacs;
    // TODO: if all of T1's control points have been marginalized, we don't need to compute these jacobians
    lie_groups::SE3d Ti = state_evaluator_->get_pose_preeval(ind_i_, (jacobians == nullptr) ? nullptr : &Ti_jacs);
    lie_groups::SE3d Tj = state_evaluator_->get_pose_preeval(ind_j_, (jacobians == nullptr) ? nullptr : &Tj_jacs);
    lie_groups::SE3d Tij = Tj * Ti.inverse();
    lie_groups::SE3d Tij_c = T_bc_ * Tij * T_bc_.inverse();
    Eigen::Vector3d p_j = Tij_c * ((Eigen::Vector3d() << u_i_, 1.0).finished() / lambda_i);
    r = sqrt_W_ * ((Eigen::Vector2d() << p_j(0)/p_j(2), p_j(1)/p_j(2)).finished() - u_j_);

    if(jacobians != nullptr)
    {
      Eigen::Matrix<double, 2, 3> dz_dpj = sqrt_W_ * 
                        (Eigen::Matrix<double, 2, 3>() << 1.0/p_j(2), 0.0, -p_j(0)/std::pow(p_j(2), 2.0),
                                                          0.0, 1.0/p_j(2), -p_j(1)/std::pow(p_j(2), 2.0)).finished();
      Eigen::Matrix<double, 2, 6> dz_dTi, dz_dTj, dz_dTij;
      dz_dTij = dz_dpj * (Eigen::Matrix<double, 3, 6>() << Eigen::Matrix3d::Identity(), -lie_groups::SO3d::hat(p_j)).finished();
      dz_dTi = -dz_dTij * (T_bc_ * Tij).Ad();
      dz_dTj = dz_dTij * T_bc_.Ad();

      for(int l = 0; l < num_state_params_; ++l)
      {
        // for marginalized control points, jacobian will be nullptr 
        if(jacobians[l] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 2, S, Eigen::RowMajor>> J(jacobians[l]);

          // initialize overlap index
          int overlap_index = -1;

          // jacobians for Ti (not overlapping and overlapping)
          if(l < state_evaluator_->get_num_params())
          {
            // determine overlap index
            auto overlap_iterator = std::find(param_index_overlap_.first.begin(), param_index_overlap_.first.end(), l);
            if(overlap_iterator != param_index_overlap_.first.end()) overlap_index = overlap_iterator - param_index_overlap_.first.begin();

            // l is not in the overlapping set
            if(overlap_index == -1) J = dz_dTi * Ti_jacs[l];
            // l is in the overlapping set
            else J = (dz_dTi * Ti_jacs[l] + dz_dTj * Tj_jacs[param_index_overlap_.second[overlap_index]]);
          }

          // jacobians for Tj (not overlapping)
          else
          {
            J = dz_dTj * Tj_jacs[l - state_evaluator_->get_num_params() + param_index_overlap_.second.size()];
          }
        }
      }

      // inverse depth jacobian
      if(jacobians[num_state_params_] != nullptr)
      {
        Eigen::Map<Eigen::Vector2d> J(jacobians[num_state_params_]);
        J = dz_dpj * (Tij_c.rotation() * (-(Eigen::Vector3d() << u_i_, 1.0).finished() / std::pow(lambda_i, 2.0)));
      }
    }

    return true;
  }

private:
  Eigen::Vector2d u_i_;
  Eigen::Vector2d u_j_;
  int ind_i_;
  int ind_j_;
  std::pair<std::vector<int>, std::vector<int>> param_index_overlap_;
  lie_groups::SE3d T_bc_;
  Eigen::Matrix2d sqrt_W_;

  std::shared_ptr<StateEvaluator<S>> state_evaluator_;

  int num_state_params_;

};

} // namespace estimator