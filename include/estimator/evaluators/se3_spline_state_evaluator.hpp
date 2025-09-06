#pragma once

#include <vector>
#include <map>
#include <memory>
#include <Eigen/Dense>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/sonxrn.hpp"
#include "spline/lie_spline.hpp"
#include "spline/sonxrn_spline.hpp"
#include "estimator/evaluators/state_evaluator.h"

namespace estimator
{

// base template, for use with SE3 splines and SO3xR3 splines
template <typename SplineT>
class SE3SplineStateEvaluator : public StateEvaluator<7>
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  SE3SplineStateEvaluator(std::shared_ptr<SplineT> spline);

  virtual lie_groups::SE3d eval_pose(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override;
  virtual Eigen::Vector3d eval_position(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual lie_groups::SO3d eval_rotation(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual Vector6d eval_twist(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override;
  virtual Eigen::Vector3d eval_vel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual Eigen::Vector3d eval_angvel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual Vector6d eval_twist_dot(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override;
  virtual Eigen::Vector3d eval_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual Eigen::Vector3d eval_angacc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override;
  virtual std::pair<Eigen::Vector3d, Eigen::Vector3d> eval_angvel_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* angvel_jacs = nullptr,
    std::vector<Eigen::Matrix<double, 3, 7>>* acc_jacs = nullptr) override;

  virtual lie_groups::SE3d get_pose_preeval(int i, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override;

  void update_pre_eval_map(std::map<int, int> const& pre_eval_map);

  virtual void find_overlapping_params(double t1, double t2, std::pair<std::vector<int>, std::vector<int>>& overlap) override;
  virtual void find_overlapping_params(int i1, int i2, std::pair<std::vector<int>, std::vector<int>>& overlap) override;

  virtual int get_num_params() override;
};


// explicit specialization for SE3 splines
template <typename SE3T>
class SE3SplineStateEvaluator<spline::LieSpline<SE3T>> : public StateEvaluator<7>
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  SE3SplineStateEvaluator(std::shared_ptr<spline::LieSpline<SE3T>> spline) :
    spline_{spline}
  {}

  virtual lie_groups::SE3d eval_pose(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SE3d T;
    std::vector<Matrix6d> js;
    spline_->eval(t, &T, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.col(6).setZero();
        j7.block<6,6>(0,0) = j;
        jacs->push_back(j7);
      }
    }

    return T;
  }

  virtual Eigen::Vector3d eval_position(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    lie_groups::SE3d T;
    std::vector<Matrix6d> js;
    spline_->eval(t, &T, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      Eigen::Matrix<double, 3, 6> dp_dT = 
        -(Eigen::Matrix<double, 3, 6>() << Eigen::Matrix3d::Identity(), -lie_groups::SO3d::hat(T.inverse().translation())).finished()
        * T.inverse().Ad();
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = dp_dT * j;
        jacs->push_back(j7);
      }
    }

    return T.inverse().translation();
  }

  virtual lie_groups::SO3d eval_rotation(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    lie_groups::SE3d T;
    std::vector<Matrix6d> js;
    spline_->eval(t, &T, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = j.block<3,6>(3,0);
        jacs->push_back(j7);
      }
    }

    return T.rotation();
  }

  virtual Vector6d eval_twist(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    Vector6d twist;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, &twist, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.col(6).setZero();
        j7.block<6,6>(0,0) = -j;
        jacs->push_back(j7);
      }
    }

    return -twist;
  }

  virtual Eigen::Vector3d eval_vel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Vector6d twist;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, &twist, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(0,0);
        jacs->push_back(j7);
      }
    }

    return -twist.head<3>();
  }

  virtual Eigen::Vector3d eval_angvel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Vector6d twist;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, &twist, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(3,0);
        jacs->push_back(j7);
      }
    }

    return -twist.tail<3>();
  }

  virtual Vector6d eval_twist_dot(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    Vector6d twist_dot;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, nullptr, &twist_dot, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.col(6).setZero();
        j7.block<6,6>(0,0) = -j;
        jacs->push_back(j7);
      }
    }

    return -twist_dot;
  }

  virtual Eigen::Vector3d eval_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Vector6d twist_dot;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, nullptr, &twist_dot, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(0,0);
        jacs->push_back(j7);
      }
    }

    return -twist_dot.head<3>();
  }

  virtual Eigen::Vector3d eval_angacc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Vector6d twist_dot;
    std::vector<Matrix6d> js;
    spline_->eval(t, nullptr, nullptr, &twist_dot, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(3,0);
        jacs->push_back(j7);
      }
    }

    return -twist_dot.tail<3>();
  }

  virtual std::pair<Eigen::Vector3d, Eigen::Vector3d> eval_angvel_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* angvel_jacs = nullptr,
    std::vector<Eigen::Matrix<double, 3, 7>>* acc_jacs = nullptr) override
  {
    Vector6d twist, twist_dot;
    std::vector<Matrix6d> twist_jacs, twist_dot_jacs;
    spline_->eval(t, nullptr, &twist, &twist_dot, nullptr, (angvel_jacs == nullptr) ? nullptr : &twist_jacs, (acc_jacs == nullptr) ? nullptr : &twist_dot_jacs);
    if(angvel_jacs != nullptr)
    {
      for(auto const& j : twist_jacs)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(3,0);
        angvel_jacs->push_back(j7);
      }
    }
    if(acc_jacs != nullptr)
    {
      for(auto const& j : twist_dot_jacs)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,6>(0,0) = -j.block<3,6>(0,0);
        acc_jacs->push_back(j7);
      }
    }

    return std::make_pair(-twist.tail<3>(), -twist_dot.head<3>());
  }

  virtual lie_groups::SE3d get_pose_preeval(int i, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SE3d T;
    std::vector<Matrix6d> js;
    spline_->get_pre_eval(pre_eval_map_[i], &T, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.col(6).setZero();
        j7.block<6,6>(0,0) = j;
        jacs->push_back(j7);
      }
    }

    return T;
  }

  void update_pre_eval_map(std::map<int, int> const& pre_eval_map)
  {
    pre_eval_map_ = pre_eval_map;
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
  std::shared_ptr<spline::LieSpline<SE3T>> spline_;

  std::map<int, int> pre_eval_map_;
};


// explicit specialization for SO3xR3 splines
template <typename SO3xR3T>
class SE3SplineStateEvaluator<spline::SOnxRnSpline<SO3xR3T>> : public StateEvaluator<7>
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  SE3SplineStateEvaluator(std::shared_ptr<spline::SOnxRnSpline<SO3xR3T>> spline) :
    spline_{spline}
  {}

  virtual lie_groups::SE3d eval_pose(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3xR3d Rxp;
    std::vector<Matrix6d> js;
    spline_->eval(t, &Rxp, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,0) = -(Rxp.rotation().matrix() * j.block<3,3>(0,0));
        j7.block<3,3>(3,3) = j.block<3,3>(3,3);
        jacs->push_back(j7);
      }
    }

    return lie_groups::SE3d(Rxp.rotation(), -(Rxp.rotation()*Rxp.translation()));
  }

  virtual Eigen::Vector3d eval_position(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Eigen::Vector3d p;
    std::vector<Eigen::Matrix3d> js;
    spline_->eval_rn(t, &p, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,0) = j;
        jacs->push_back(j7);
      }
    }

    return p;
  }

  virtual lie_groups::SO3d eval_rotation(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3d R;
    std::vector<Eigen::Matrix3d> js;
    spline_->eval_son(t, &R, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,3) = j;
        jacs->push_back(j7);
      }
    }

    return R;
  }

  virtual Vector6d eval_twist(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3d R;
    Eigen::Vector3d angvel, vel;
    std::vector<Eigen::Matrix3d> jR, jom, jv;
    spline_->eval_son(t, &R, &angvel, nullptr, (jacs == nullptr) ? nullptr : &jR, (jacs == nullptr) ? nullptr : &jom);
    spline_->eval_rn(t, nullptr, &vel, nullptr, nullptr, (jacs == nullptr) ? nullptr : &jv);
    if(jacs != nullptr)
    {
      for(int i = 0; i < jR.size(); ++i)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,0) = R.matrix() * jv[i];
        j7.block<3,3>(0,3) = -lie_groups::SO3d::hat(R*vel) * jR[i];
        j7.block<3,3>(3,3) = -jom[i];
        jacs->push_back(j7);
      }
    }

    return (Vector6d() << R * vel, -angvel).finished();
  }

  virtual Eigen::Vector3d eval_vel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3d R;
    Eigen::Vector3d vel;
    std::vector<Eigen::Matrix3d> jR, jv;
    spline_->eval_son(t, &R, nullptr, nullptr, (jacs == nullptr) ? nullptr : &jR);
    spline_->eval_rn(t, nullptr, &vel, nullptr, nullptr, (jacs == nullptr) ? nullptr : &jv);
    if(jacs != nullptr)
    {
      for(int i = 0; i < jR.size(); ++i)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,3>(0,0) = R.matrix() * jv[i];
        j7.block<3,3>(0,3) = -lie_groups::SO3d::hat(R*vel) * jR[i];
        jacs->push_back(j7);
      }
    }

    return R * vel;
  }

  virtual Eigen::Vector3d eval_angvel(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Eigen::Vector3d angvel;
    std::vector<Eigen::Matrix3d> js;
    spline_->eval_son(t, nullptr, &angvel, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,3) = -j;
        jacs->push_back(j7);
      }
    }

    return -angvel;
  }

  virtual Vector6d eval_twist_dot(double t, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3d R;
    Eigen::Vector3d angacc, acc;
    std::vector<Eigen::Matrix3d> jR, jalpha, ja;
    spline_->eval_son(t, &R, nullptr, &angacc, (jacs == nullptr) ? nullptr : &jR, nullptr, (jacs == nullptr) ? nullptr : &jalpha);
    spline_->eval_rn(t, nullptr, nullptr, &acc, nullptr, nullptr, (jacs == nullptr) ? nullptr : &ja);
    if(jacs != nullptr)
    {
      for(int i = 0; i < jR.size(); ++i)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,0) = R.matrix() * ja[i];
        j7.block<3,3>(0,3) = -lie_groups::SO3d::hat(R*acc) * jR[i];
        j7.block<3,3>(3,3) = -jalpha[i];
        jacs->push_back(j7);
      }
    }

    return (Vector6d() << R * acc, -angacc).finished();
  }

  virtual Eigen::Vector3d eval_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3d R;
    Eigen::Vector3d acc;
    std::vector<Eigen::Matrix3d> jR, ja;
    spline_->eval_son(t, &R, nullptr, nullptr, (jacs == nullptr) ? nullptr : &jR);
    spline_->eval_rn(t, nullptr, nullptr, &acc, nullptr, nullptr, (jacs == nullptr) ? nullptr : &ja);
    if(jacs != nullptr)
    {
      for(int i = 0; i < jR.size(); ++i)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,3>(0,0) = R.matrix() * ja[i];
        j7.block<3,3>(0,3) = -lie_groups::SO3d::hat(R*acc) * jR[i];
        jacs->push_back(j7);
      }
    }

    return R * acc;
  }

  virtual Eigen::Vector3d eval_angacc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* jacs = nullptr) override
  {
    Eigen::Vector3d angacc;
    std::vector<Eigen::Matrix3d> js;
    spline_->eval_son(t, nullptr, nullptr, &angacc, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,3) = -j;
        jacs->push_back(j7);
      }
    }

    return -angacc;
  }

  virtual std::pair<Eigen::Vector3d, Eigen::Vector3d> eval_angvel_acc(double t, std::vector<Eigen::Matrix<double, 3, 7>>* angvel_jacs = nullptr,
    std::vector<Eigen::Matrix<double, 3, 7>>* acc_jacs = nullptr) override
  {
    lie_groups::SO3d R;
    Eigen::Vector3d angvel, acc;
    std::vector<Eigen::Matrix3d> jR, jom, ja;
    spline_->eval_son(t, &R, &angvel, nullptr, (acc_jacs == nullptr) ? nullptr : &jR, (angvel_jacs == nullptr) ? nullptr : &jom);
    spline_->eval_rn(t, nullptr, nullptr, &acc, nullptr, nullptr, (acc_jacs == nullptr) ? nullptr : &ja);
    if(angvel_jacs != nullptr)
    {
      for(auto const& j : jom)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,3) = -j;
        angvel_jacs->push_back(j7);
      }
    }
    if(acc_jacs != nullptr)
    {
      for(int i = 0; i < jR.size(); ++i)
      {
        Eigen::Matrix<double, 3, 7> j7;
        j7.col(6).setZero();
        j7.block<3,3>(0,0) = R.matrix() * ja[i];
        j7.block<3,3>(0,3) = -lie_groups::SO3d::hat(R*acc) * jR[i];
        acc_jacs->push_back(j7);
      }
    }

    return std::make_pair(-angvel, R * acc);
  }

  virtual lie_groups::SE3d get_pose_preeval(int i, std::vector<Eigen::Matrix<double, 6, 7>>* jacs = nullptr) override
  {
    lie_groups::SO3xR3d Rxp;
    std::vector<Matrix6d> js;
    spline_->get_pre_eval(pre_eval_map_[i], &Rxp, nullptr, nullptr, (jacs == nullptr) ? nullptr : &js);
    if(jacs != nullptr)
    {
      for(auto const& j : js)
      {
        Eigen::Matrix<double, 6, 7> j7;
        j7.setZero();
        j7.block<3,3>(0,0) = -(Rxp.rotation().matrix() * j.block<3,3>(0,0));
        j7.block<3,3>(3,3) = j.block<3,3>(3,3);
        jacs->push_back(j7);
      }
    }

    return lie_groups::SE3d(Rxp.rotation(), -(Rxp.rotation()*Rxp.translation()));
  }

  void update_pre_eval_map(std::map<int, int> const& pre_eval_map)
  {
    pre_eval_map_ = pre_eval_map;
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
  std::shared_ptr<spline::SOnxRnSpline<SO3xR3T>> spline_;

  // map from frame id to preevaluation time index
  std::map<int, int> pre_eval_map_;

};

} // namespace estimator