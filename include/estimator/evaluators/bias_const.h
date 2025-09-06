#pragma once

#include <vector>
#include <deque>
#include <memory>
#include <Eigen/Dense>

#include <iostream>

namespace estimator
{

// VectorS can either be Eigen::Vector or Eigen::Map<Eigen::Vector>
template <typename VectorS, int S>
struct BiasConst
{
  BiasConst()
  {}

  BiasConst(std::shared_ptr<std::deque<VectorS>> b, std::vector<double> t) :
    biases{b}, times{t}
  {
    assert(times.size() == biases->size() + 1);
  }

  int get_index(double t)
  {
    assert(t >= times[0] && t <= times.back());
    int ind = 0;
    while(ind < (biases->size() - 1) && t >= times[ind + 1]) ++ind;
    return ind;
  }

  Eigen::Matrix<double, S, 1> get_bias(double t)
  {
    return biases->at(get_index(t));
  }

  void insert(VectorS bias, double time)
  {
    biases->push_back(bias);
    times.push_back(time);
  }

  void remove_last()
  {
    biases->pop_front();
    times.erase(times.begin());
  }

  void update_most_recent_time(double t)
  {
    if(t > times.back()) times.back() = t;
  }

  void clear()
  {
    biases->clear();
    times.clear();
  }

  std::shared_ptr<std::deque<VectorS>> biases;
  std::vector<double> times;
};

} // namespace estimator