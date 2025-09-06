#pragma once

#include <vector>
#include <memory>
#include "ceres/ceres.h"

namespace estimator
{

template <typename SplineT>
class SplinePoseEvalCallback : public ceres::EvaluationCallback
{
public:
  SplinePoseEvalCallback(std::vector<bool> deriv_eval) :
    derivatives_to_eval_{deriv_eval}
  {}

  SplinePoseEvalCallback(std::shared_ptr<SplineT> spl, std::vector<double> t_vec, std::vector<bool> deriv_eval) :
    spline_{spl}, t_vec_{t_vec}, derivatives_to_eval_{deriv_eval}
  {}

  void set_spline(std::shared_ptr<SplineT> spl)
  {
    spline_ = spl;
  }

  virtual void PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point)
  {
    spline_->pre_eval(t_vec_, derivatives_to_eval_[0], derivatives_to_eval_[1], derivatives_to_eval_[2],
        (evaluate_jacobians && derivatives_to_eval_[0]), (evaluate_jacobians && derivatives_to_eval_[1]), 
        (evaluate_jacobians && derivatives_to_eval_[2]));
  }

  void update_eval_times(std::vector<double>& times)
  {
    t_vec_ = times;
  }


private:
  std::shared_ptr<SplineT> spline_;
  std::vector<double> t_vec_; // vector of times at which to evaluate the spline
  std::vector<bool> derivatives_to_eval_; // contains three bools telling which of the 
                                         // {0,1,2}-th derivatives to evaluate

};

} // namespace estimator