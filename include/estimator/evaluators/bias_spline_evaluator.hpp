#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>

#include "spline/rn_spline.hpp"
#include "estimator/evaluators/bias_evaluator.h"

namespace estimator
{

template <int S>
class BiasSplineEvaluator : public BiasEvaluator<S>
{
private:
  using VectorSd = Eigen::Matrix<double, S, 1>;
  using MatrixSd = Eigen::Matrix<double, S, S>;

public:
  BiasSplineEvaluator(std::shared_ptr<spline::RnSpline<Eigen::Map<VectorSd>, S>> spline) :
    spline_{spline}
  {}
  
  virtual VectorSd eval_bias(double t, std::vector<MatrixSd>* jacs = nullptr) override
  {
    VectorSd bias;
    spline_->eval(t, &bias, nullptr, nullptr, jacs);
    return bias;
  }

  virtual VectorSd eval_bias_velocity(double t, std::vector<MatrixSd>* jacs = nullptr) override
  {
    VectorSd bias_vel;
    spline_->eval(t, nullptr, &bias_vel, nullptr, nullptr, jacs);
    return bias_vel;
  }

  virtual void find_overlapping_params(double t1, double t2, std::pair<std::vector<int>, std::vector<int>>& overlap) override
  {
    assert(t2 > t1);
    int m = spline_->get_i(t1);
    int n = spline_->get_i(t2);
    for(int j = (n - m); j < spline_->get_order(); ++j)
    {
      overlap.first.push_back(j);
      overlap.second.push_back(j - (n - m));
    }
  }

  virtual void find_overlapping_params(int i1, int i2, std::pair<std::vector<int>, std::vector<int>>& overlap) override
  {
    int m = spline_->get_pre_eval(i1);
    int n = spline_->get_pre_eval(i2);
    assert(n >= m); // this means that t1(i1) < t2(i2)
    for(int j = (n - m); j < spline_->get_order(); ++j)
    {
      overlap.first.push_back(j);
      overlap.second.push_back(j - (n - m));
    }
  }

  virtual int get_num_params() override
  {
    return spline_->get_order();
  }

private:
  std::shared_ptr<spline::RnSpline<Eigen::Map<VectorSd>, S>> spline_;

};

} // estimator