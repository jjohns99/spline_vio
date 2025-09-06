#pragma once

#include <vector>
#include <Eigen/Dense>

namespace estimator
{

template <int S>
class BiasEvaluator
{
private:
  using VectorSd = Eigen::Matrix<double, S, 1>;

public:
  virtual VectorSd eval_bias(double t, std::vector<Eigen::Matrix<double, S, S>>* jacs = nullptr) = 0;
  // bias splines will allow for evaluating velocity
  virtual VectorSd eval_bias_velocity(double t, std::vector<Eigen::Matrix<double, S, S>>* jacs = nullptr) = 0;

  // determine if two evaluation times are influenced by the same parameters, and return parameter matches
  // (indexed by (t1 param index, t2 param index))
  virtual void find_overlapping_params(double t1, double t2, std::pair<std::vector<int>, std::vector<int>>& overlap) = 0;
  virtual void find_overlapping_params(int i1, int i2, std::pair<std::vector<int>, std::vector<int>>& overlap) = 0;

  virtual int get_num_params() = 0;
  int get_param_size() { return S; }
};

} // estimator