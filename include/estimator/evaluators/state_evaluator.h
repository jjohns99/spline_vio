#pragma once

#include <vector>
#include <Eigen/Dense>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"

namespace estimator
{

template <int S>
class StateEvaluator
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;

public:
  // evaluate pose (inertial to body)
  virtual lie_groups::SE3d eval_pose(double t, std::vector<Eigen::Matrix<double, 6, S>>* jacs = nullptr) = 0;
  // evaluate position (of body wrt inertial expressed in inertial)
  virtual Eigen::Vector3d eval_position(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate rotation (from inertial to body)
  virtual lie_groups::SO3d eval_rotation(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate twist (of body wrt inertial expressed in body)
  virtual Vector6d eval_twist(double t, std::vector<Eigen::Matrix<double, 6, S>>* jacs = nullptr) = 0;
  // evaluate velocity (of body wrt inertial expressed in body)
  virtual Eigen::Vector3d eval_vel(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate angular velocity (of body wrt inertial expressed in body)
  virtual Eigen::Vector3d eval_angvel(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate derivative of twist (of body wrt inertial expressed in body)
  virtual Vector6d eval_twist_dot(double t, std::vector<Eigen::Matrix<double, 6, S>>* jacs = nullptr) = 0;
  // evaluate acceleration (of body wrt inertial expressed in body)
  virtual Eigen::Vector3d eval_acc(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate angular acceleration (of body wrt inertial expressed in body)
  virtual Eigen::Vector3d eval_angacc(double t, std::vector<Eigen::Matrix<double, 3, S>>* jacs = nullptr) = 0;
  // evaluate angular velocity and acceleration (of body wrt inertial expressed in body) simultaneously.
  // helpful for evaluating imu measurements
  virtual std::pair<Eigen::Vector3d, Eigen::Vector3d> eval_angvel_acc(double t, std::vector<Eigen::Matrix<double, 3, S>>* angvel_jacs = nullptr,
    std::vector<Eigen::Matrix<double, 3, S>>* acc_jacs = nullptr) = 0;

  // these functions allow for using spline preevaluation. Especially useful for camera keyframe poses
  virtual lie_groups::SE3d get_pose_preeval(int i, std::vector<Eigen::Matrix<double, 6, S>>* jacs = nullptr) = 0;

  // determine if two evaluation times are influenced by the same parameters, and return parameter matches
  // (indexed by (t1 param index, t2 param index))
  virtual void find_overlapping_params(double t1, double t2, std::pair<std::vector<int>, std::vector<int>>& overlap) = 0;
  virtual void find_overlapping_params(int i1, int i2, std::pair<std::vector<int>, std::vector<int>>& overlap) = 0;

  virtual int get_num_params() = 0;
  int get_param_size() { return S; }
};

} // estimator