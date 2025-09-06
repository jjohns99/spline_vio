#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>

#include "estimator/evaluators/bias_const.h"
#include "estimator/evaluators/bias_evaluator.h"

namespace estimator
{

// VectorS can either be Eigen::Vector or Eigen::Map<Eigen::Vector>
template <typename VectorS, int S>
class BiasConstEvaluator : public BiasEvaluator<S>
{
private:
  using VectorSd = Eigen::Matrix<double, S, 1>;
  using MatrixSd = Eigen::Matrix<double, S, S>;

public:
  BiasConstEvaluator(std::shared_ptr<BiasConst<VectorS, S>> biases) :
    biases_{biases}
  {}
  
  virtual VectorSd eval_bias(double t, std::vector<MatrixSd>* jacs = nullptr) override
  {
    VectorSd bias = biases_->get_bias(t);
    if(jacs != nullptr) jacs->push_back(MatrixSd::Identity());
    return bias;
  }

  virtual VectorSd eval_bias_velocity(double t, std::vector<MatrixSd>* jacs = nullptr) override
  {
    // these biases are constant and do not have velocity
    if(jacs != nullptr) jacs->push_back(MatrixSd::Zero());
    return VectorSd::Zero();
  }

  void find_overlapping_params(double t1, double t2, std::pair<std::vector<int>, std::vector<int>>& overlap) override
  {
    if(biases_->get_index(t1) == biases_->get_index(t2))
    {
      overlap.first.push_back(0);
      overlap.second.push_back(0);
    }
  }

  void find_overlapping_params(int i1, int i2, std::pair<std::vector<int>, std::vector<int>>& overlap) override
  {
    if(i1 == i2)
    {
      overlap.first.push_back(0);
      overlap.second.push_back(0);
    }
  }

  virtual int get_num_params() override
  {
    return 1;
  }

private:
  std::shared_ptr<BiasConst<VectorS, S>> biases_;

};

} // estimator