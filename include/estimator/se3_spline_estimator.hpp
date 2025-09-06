#pragma once

#include <vector>
#include <memory>
#include <set>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "spline/rn_spline.hpp"
#include "estimator/estimator_params.h"
#include "estimator/evaluators/se3_spline_state_evaluator.hpp"
#include "estimator/evaluators/bias_spline_evaluator.hpp"
#include "estimator/evaluators/bias_const_evaluator.hpp"
#include "estimator/evaluators/bias_const.h"
#include "estimator/residuals/reprojection_residual.hpp"
#include "estimator/residuals/imu_residual.hpp"
#include "estimator/residuals/bias_walk_residual.hpp"
#include "estimator/residuals/bias_velocity_residual.hpp"
#include "estimator/parameterizations/lie_parameterization.hpp"
#include "estimator/callbacks/spline_pose_eval_callback.hpp"
#include "estimator/managers/frame.h"
#include "estimator/managers/feature.h"
#include "estimator/managers/feature_manager.h"
#include "estimator/managers/imu_measurement.h"
#include "estimator/managers/bias_constraint.h"
#include "estimator/managers/imu_manager.h"

namespace estimator
{

template <typename SplineT>
class SE3SplineEstimator
{
private:
  using SE3T = typename SplineT::GroupT;
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using BiasConstT = BiasConst<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  SE3SplineEstimator(EstimatorParams const& params) :
    est_params_{params}, last_was_keyframe_{false}, initialized_{false}, current_is_keyframe_{false},
    latest_gyro_bias_const_resid_{nullptr}, latest_accel_bias_const_resid_{nullptr}
  {
    // instantiate pose eval callback
    pose_eval_callback_.reset(new SplinePoseEvalCallback<SplineT>(std::vector<bool>{true, false, false}));

    // set ceres problem options
    ceres::Problem::Options problem_options;
    problem_options.enable_fast_removal = true;
    // problem_options.disable_all_safety_checks = true;
    problem_options.evaluation_callback = pose_eval_callback_.get();

    // instantiate ceres problem
    problem_.reset(new ceres::Problem(problem_options));

    // instatiate param ordering
    param_ordering_.reset(new ceres::ParameterBlockOrdering());

    // instantiate managers
    feature_manager_.reset(new FeatureManager(est_params_.minimum_keyframes_for_feature_inclusion));
    imu_manager_.reset(new ImuManager());
  }

  void set_imu_extrinsics(lie_groups::SE3d const& T_bc, double time_offset)
  {
    T_bc_ = T_bc;
    imu_cam_time_offset_ = time_offset;
  }

  void set_imu_noise(Eigen::Matrix3d const& gyro_cov, Eigen::Matrix3d const& accel_cov,
    Eigen::Matrix3d const& gyro_bias_cov_rate, Eigen::Matrix3d const& accel_bias_cov_rate)
  {
    Eigen::LLT<Matrix6d> imu_chol((Matrix6d() << gyro_cov.inverse(), Eigen::Matrix3d::Zero(),
                                                 Eigen::Matrix3d::Zero(), accel_cov.inverse()).finished());
    imu_sqrt_W_ = imu_chol.matrixL().transpose();

    Eigen::LLT<Eigen::Matrix3d> gyro_bias_chol(gyro_bias_cov_rate.inverse());
    gyro_bias_sqrt_W_rate_ = gyro_bias_chol.matrixL().transpose();

    Eigen::LLT<Eigen::Matrix3d> accel_bias_chol(accel_bias_cov_rate.inverse());
    accel_bias_sqrt_W_rate_ = accel_bias_chol.matrixL().transpose();    
  }

  void set_cam_noise(Eigen::Matrix2d const& image_pix_cov, Eigen::Matrix3d const& K)
  {
    Eigen::Matrix2d image_norm_cov = K.block<2,2>(0,0).inverse() * image_pix_cov * 
                                     K.block<2,2>(0,0).inverse().transpose();
    Eigen::LLT<Eigen::Matrix2d> image_chol(image_norm_cov.inverse());
    image_sqrt_W_ = image_chol.matrixL().transpose();
  }

  void new_imu_measurement(Eigen::Vector3d const& gyro, Eigen::Vector3d const& accel, double t)
  {
    // step estimator forward in time (add new cps, update active times, etc.)
    if(initialized_) step_forward(t + imu_cam_time_offset_, false);

    ImuMeasurement imu_meas;
    imu_meas.timestamp = t + imu_cam_time_offset_;
    imu_meas.gyro = gyro;
    imu_meas.accel = accel;

    // only create imu residuals if the problem has been initialized
    if(initialized_) imu_meas.resid_block_id = add_imu_measurement_to_problem(gyro, accel, imu_meas.timestamp);
    // if not initialized, existing imu measurements will be added to problem
    // during initialization

    imu_manager_->add_measurement(imu_meas);
  }

  void new_image_frame(Frame const& frame)
  {
    current_frame_id_ = frame.frame_id;
    current_frame_time_ = frame.timestamp;
    current_is_keyframe_ = frame.new_keyframe;

    std::cout << "New frame\n";
    std::cout << frame.features.size() << " " << frame.new_keyframe << "\n";

    // step estimator forward in time (add new cps, update active times, etc.)
    if(initialized_) step_forward(frame.timestamp, frame.new_keyframe);

    if(frame.new_keyframe)
    {
      keyframe_history_[frame.frame_id] = frame.timestamp;
      active_keyframes_[frame.frame_id] = frame.timestamp;
    }

    std::vector<int> new_features, updated_features;
    feature_manager_->update_features(frame, new_features, updated_features);

    std::cout << "New and updated features: ";
    std::cout << new_features.size() << " " << updated_features.size() << "\n\n";

    // if there are new features for the first time, it means that enough 
    // parallax has been observed to initialize the estimator
    if(!initialized_ && new_features.size()) initialize();

    std::cout << "Start adding new features\n";

    for(int const& new_id : new_features)
    {
      Feature& feature = feature_manager_->get_features()[new_id];

      // set anchor frame time
      auto image_it = keyframe_history_.find(feature.anchor_frame_id);
      assert(image_it != keyframe_history_.end()); // this shouldn't happen
      feature.anchor_frame_time = image_it->second;

      // instantiate inverse depth
      double* inv_depth = new double(1.0);
      feature.inv_depth = inv_depth;

      problem_->AddParameterBlock(inv_depth, 1);
      param_ordering_->AddElementToGroup(inv_depth, 0);

      // create residual blocks for new features
      for(auto& view_it : feature.views)
      {
        double timestamp = (view_it.first == current_frame_id_) ? current_frame_time_
                                                                : active_keyframes_[view_it.first];
        
        std::pair<std::vector<int>, std::vector<int>> cp_overlap;
        state_evaluator_->find_overlapping_params(feature.anchor_frame_time, timestamp, cp_overlap);
        ceres::CostFunction* r_reproj = new ReprojectionResidual<7>(feature.anchor_measurement, view_it.second.measurement, 
          feature.anchor_frame_id, view_it.first, T_bc_, image_sqrt_W_, cp_overlap, state_evaluator_);

        int cp_index_i = spline_->get_i(feature.anchor_frame_time);
        int cp_index_j = spline_->get_i(timestamp);
        std::vector<double*> r_params;
        for(int ii = 0; ii < spline_->get_order(); ++ii)
        {
          // check if control point is in overlapping set
          if(std::find(cp_overlap.first.begin(), cp_overlap.first.end(), ii) == cp_overlap.first.end())
            r_params.push_back(ctrl_pts_->at(cp_index_i + 1 + ii).data());
        }
        for(int jj = 0; jj < spline_->get_order(); ++jj)
          r_params.push_back(ctrl_pts_->at(cp_index_j + 1 + jj).data());
        r_params.push_back(feature.inv_depth);

        view_it.second.resid_block_id = problem_->AddResidualBlock(r_reproj, nullptr, r_params);
      }
    }

    std::cout << "Start updating existing features\n";

    // create residual blocks for existing features in current frame
    for(int const& update_id : updated_features)
    {
      Feature& feature = feature_manager_->get_features()[update_id];
      
      std::pair<std::vector<int>, std::vector<int>> cp_overlap;
      state_evaluator_->find_overlapping_params(feature.anchor_frame_time, current_frame_time_, cp_overlap);
      auto view_it = feature.views.find(current_frame_id_);
      ceres::CostFunction* r_reproj = new ReprojectionResidual<7>(feature.anchor_measurement, view_it->second.measurement, 
        feature.anchor_frame_id, current_frame_id_, T_bc_, image_sqrt_W_, cp_overlap, state_evaluator_);

      int cp_index_i = spline_->get_i(feature.anchor_frame_time);
      int cp_index_j = spline_->get_i(current_frame_time_);
      std::vector<double*> r_params;
      for(int ii = 0; ii < spline_->get_order(); ++ii)
      {
        // check if control point is in overlapping set
        if(std::find(cp_overlap.first.begin(), cp_overlap.first.end(), ii) == cp_overlap.first.end()) 
          r_params.push_back(ctrl_pts_->at(cp_index_i + 1 + ii).data());
      }
      for(int jj = 0; jj < spline_->get_order(); ++jj)
        r_params.push_back(ctrl_pts_->at(cp_index_j + 1 + jj).data());
      r_params.push_back(feature.inv_depth);

      view_it->second.resid_block_id = problem_->AddResidualBlock(r_reproj, nullptr, r_params);
    }

    // if sliding window is too large, marginalize last keyframe
    if(frame.new_keyframe && active_keyframes_.size() > est_params_.num_keyframes_in_window)
    {
      // maps are ordered in ascending order by default, so map.begin() will point to first keyframe
      int keyframe_to_remove = active_keyframes_.begin()->first;

      std::cout << "Remove keyframe " << keyframe_to_remove << "\n";

      // remove features, residual blocks, and parameter blocks
      std::vector<ceres::ResidualBlockId> residuals_to_delete;
      std::vector<double*> parameters_to_delete;
      feature_manager_->remove_frame(keyframe_to_remove, residuals_to_delete, parameters_to_delete);
      for(auto const& resid_block_id : residuals_to_delete) problem_->RemoveResidualBlock(resid_block_id);
      for(auto const& param : parameters_to_delete)
      {
        param_ordering_->Remove(param);
        problem_->RemoveParameterBlock(param);
      }

      // determine control points to marginalize
      double new_oldest_keyframe_time = (++active_keyframes_.begin())->second;
      int marginalize_index = spline_->get_i(active_keyframes_[keyframe_to_remove]) + 1;
      while(marginalize_index < spline_->get_i(new_oldest_keyframe_time) + 1)
      {
        problem_->SetParameterBlockConstant(ctrl_pts_->at(marginalize_index).data());
        ++marginalize_index;
      }

      // remove IMU factors that are older than the last keyframe
      std::vector<ceres::ResidualBlockId> imu_residuals_to_delete = imu_manager_->remove_old_measurements(new_oldest_keyframe_time);
      for(auto const& resid_block_id : imu_residuals_to_delete) problem_->RemoveResidualBlock(resid_block_id);

      // set bias parameters constant, remove bias walk residuals
      if(est_params_.use_bias_splines)
      {
        double old_oldest_constraint_time = imu_manager_->get_bias_constraints()[0].timestamp_j;

        std::vector<ceres::ResidualBlockId> bias_residuals_to_delete = imu_manager_->remove_old_bias_constraints(new_oldest_keyframe_time);
        for(auto const& resid_block_id : bias_residuals_to_delete) problem_->RemoveResidualBlock(resid_block_id);

        double new_oldest_constraint_time = imu_manager_->get_bias_constraints()[0].timestamp_j;

        int bias_marginalization_index = gyro_bias_spline_->get_i(old_oldest_constraint_time) + 1;
        while(bias_marginalization_index < gyro_bias_spline_->get_i(new_oldest_constraint_time) + 1)
        {
          problem_->SetParameterBlockConstant(gyro_bias_ctrl_pts_->at(bias_marginalization_index).data());
          problem_->SetParameterBlockConstant(accel_bias_ctrl_pts_->at(bias_marginalization_index).data());
          ++bias_marginalization_index;
        }
      }
      else
      {
        param_ordering_->Remove(gyro_bias_const_data_->at(0).data());
        param_ordering_->Remove(accel_bias_const_data_->at(0).data());
        problem_->RemoveParameterBlock(gyro_bias_const_data_->at(0).data());
        problem_->RemoveParameterBlock(accel_bias_const_data_->at(0).data());
        gyro_bias_const_->remove_last();
        accel_bias_const_->remove_last();
        // dont need to remove residuals because they are removed by RemoveParameterBlock
        imu_manager_->remove_old_bias_constraints(new_oldest_keyframe_time);
      }

      active_keyframes_.erase(active_keyframes_.begin());
    }

    // need to remove feature views from previous frame if last frame wasn't a keyframe
    if(initialized_ && !last_was_keyframe_)
    {
      std::vector<ceres::ResidualBlockId> residuals_to_delete;
      std::vector<double*> parameters_to_delete; // this should remain empty
      feature_manager_->remove_frame(last_frame_id_, residuals_to_delete, parameters_to_delete);

      std::cout << "Deleting last image. resids: " << residuals_to_delete.size() << ", params: " << parameters_to_delete.size() << "\n";

      for(auto const& resid_block_id : residuals_to_delete) problem_->RemoveResidualBlock(resid_block_id);
      for(auto const& param : parameters_to_delete)
      {
        param_ordering_->Remove(param);
        problem_->RemoveParameterBlock(param);
      }
    }

    last_was_keyframe_ = frame.new_keyframe;
    last_frame_id_ = frame.frame_id;
    last_frame_time_ = frame.timestamp;

    std::cout << "Done adding new image\n\n";
  }

  void initialize()
  {
    // find initial start and end time
    double start_time = active_keyframes_.begin()->second;
    double end_time = imu_manager_->get_measurements().size() ? 
                        std::max((--active_keyframes_.end())->second, imu_manager_->get_measurements().back().timestamp)
                        : (--active_keyframes_.end())->second;

    // initialize state spline
    int num_cp = static_cast<int>(std::ceil((end_time - start_time)/est_params_.spline_dt)) + est_params_.spline_k;
    ctrl_pts_.reset(new std::vector<SE3T>);
    for(int i = 0; i < num_cp; ++i)
      ctrl_pts_->emplace_back(new double[7]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0});
    spline_.reset(new SplineT(est_params_.spline_k));
    spline_->init_ctrl_pts(ctrl_pts_, start_time, est_params_.spline_dt);

    // add parameters to the problem
    for(auto& ctrl_pt : *ctrl_pts_)
    {
      problem_->AddParameterBlock(ctrl_pt.data(), 7, new LieParameterization<typename SE3T::NonmapT>());
      param_ordering_->AddElementToGroup(ctrl_pt.data(), 1);
    }

    // TODO: this won't work because the whole trajectory needs to be gravity aligned
    // set the first control point constant at identity
    // problem_->SetParameterBlockConstant(ctrl_pts_->at(0).data());
    // problem_->SetParameterBlockConstant(ctrl_pts_->at(1).data());

    // initialize state evaluator
    state_evaluator_.reset(new SE3SplineStateEvaluator<SplineT>(spline_));

    // pass spline pointer to pose evaluation callback
    pose_eval_callback_->set_spline(spline_);

    // initialize biases
    if(est_params_.use_bias_splines)
    {
      // initialize bias control points
      int num_bias_cp = static_cast<int>(std::ceil((end_time - start_time)/est_params_.bias_spline_dt)) + est_params_.bias_spline_k;
      gyro_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
      accel_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
      for(int i = 0; i < num_bias_cp; ++i)
      {
        gyro_bias_ctrl_pts_->emplace_back(new double[3]{0.0, 0.0, 0.0});
        accel_bias_ctrl_pts_->emplace_back(new double[3]{0.0, 0.0, 0.0});
      }

      // initialize bias splines
      gyro_bias_spline_.reset(new BiasSplineT(est_params_.bias_spline_k));
      accel_bias_spline_.reset(new BiasSplineT(est_params_.bias_spline_k));

      gyro_bias_spline_->init_ctrl_pts(gyro_bias_ctrl_pts_, start_time, est_params_.bias_spline_dt);
      accel_bias_spline_->init_ctrl_pts(accel_bias_ctrl_pts_, start_time, est_params_.bias_spline_dt);

      // add parameters to the problem
      for(auto& ctrl_pt : *gyro_bias_ctrl_pts_)
      {
        problem_->AddParameterBlock(ctrl_pt.data(), 3);
        param_ordering_->AddElementToGroup(ctrl_pt.data(), 2);
      }
      for(auto& ctrl_pt : *accel_bias_ctrl_pts_)
      {
        problem_->AddParameterBlock(ctrl_pt.data(), 3);
        param_ordering_->AddElementToGroup(ctrl_pt.data(), 3);
      }

      // initialize bias evaluators
      gyro_bias_evaluator_.reset(new BiasSplineEvaluator<3>(gyro_bias_spline_));
      accel_bias_evaluator_.reset(new BiasSplineEvaluator<3>(accel_bias_spline_));

      // find bias sample times
      std::vector<double> bias_sample_times;
      bias_sample_times.push_back(start_time);
      while((bias_sample_times.back() + est_params_.bias_spline_sample_period) < end_time)
        bias_sample_times.push_back(bias_sample_times.back() + est_params_.bias_spline_sample_period);
      
      // create bias velocity residuals
      std::vector<BiasConstraint> bias_constraints;
      for(double const& t : bias_sample_times)
      {
        BiasConstraint bias_constraint;
        bias_constraint.timestamp_i = t;
        bias_constraint.timestamp_j = -1.0; // this will not be used

        ceres::CostFunction* r_gyro_bias = new BiasVelocityResidual<3>(t, gyro_bias_sqrt_W_rate_, gyro_bias_evaluator_);
        ceres::CostFunction* r_accel_bias = new BiasVelocityResidual<3>(t, accel_bias_sqrt_W_rate_, accel_bias_evaluator_);

        std::vector<double*> r_gyro_params;
        int gyro_bias_cp_index = gyro_bias_spline_->get_i(t);
        for(int ii = 0; ii < gyro_bias_spline_->get_order(); ++ii)
          r_gyro_params.push_back(gyro_bias_ctrl_pts_->at(gyro_bias_cp_index + 1 + ii).data());

        std::vector<double*> r_accel_params;
        int accel_bias_cp_index = accel_bias_spline_->get_i(t);
        for(int ii = 0; ii < accel_bias_spline_->get_order(); ++ii)
          r_accel_params.push_back(accel_bias_ctrl_pts_->at(accel_bias_cp_index + 1 + ii).data());

        bias_constraint.gyro_resid_block_id = problem_->AddResidualBlock(r_gyro_bias, nullptr, r_gyro_params);
        bias_constraint.accel_resid_block_id = problem_->AddResidualBlock(r_accel_bias, nullptr, r_accel_params);
        
        bias_constraints.push_back(bias_constraint);
      }
      imu_manager_->add_bias_constraints(bias_constraints);
    }
    else
    {
      // initialize bias const
      // we need one bias const parameter between each pair of keyframes
      gyro_bias_const_data_.reset(new std::deque<Eigen::Map<Eigen::Vector3d>>);
      accel_bias_const_data_.reset(new std::deque<Eigen::Map<Eigen::Vector3d>>);

      std::vector<double> bias_const_times;
      for(auto const& kf_it : active_keyframes_)
      {
        bias_const_times.push_back(kf_it.second);
        gyro_bias_const_data_->emplace_back(new double[3]{0.0, 0.0, 0.0});
        accel_bias_const_data_->emplace_back(new double[3]{0.0, 0.0, 0.0});
      }
      bias_const_times.push_back(end_time);
      // this last time will need to be walked forward whenever a new measurement arrives that is not
      // a new keyframe

      // add parameters to the problem
      for(auto& const_data : *gyro_bias_const_data_)
      {
        problem_->AddParameterBlock(const_data.data(), 3);
        param_ordering_->AddElementToGroup(const_data.data(), 2);
      }
      for(auto& const_data : *accel_bias_const_data_)
      {
        problem_->AddParameterBlock(const_data.data(), 3);
        param_ordering_->AddElementToGroup(const_data.data(), 3);
      }

      // initialize bias const
      gyro_bias_const_.reset(new BiasConstT(gyro_bias_const_data_, bias_const_times));
      accel_bias_const_.reset(new BiasConstT(accel_bias_const_data_, bias_const_times));

      // initialize bias evaluators
      gyro_bias_evaluator_.reset(new BiasConstEvaluator<Eigen::Map<Eigen::Vector3d>, 3>(gyro_bias_const_));
      accel_bias_evaluator_.reset(new BiasConstEvaluator<Eigen::Map<Eigen::Vector3d>, 3>(accel_bias_const_));

      // find bias sample times
      std::vector<double> bias_sample_times;
      for(int i = 1; i < bias_const_times.size(); ++i)
        bias_sample_times.push_back((bias_const_times[i] + bias_const_times[i-1])/2.0);

      // create bias walk residuals
      std::vector<BiasConstraint> bias_constraints;
      for(int i = 1; i < bias_sample_times.size(); ++i)
      {
        BiasConstraint bias_constraint;
        bias_constraint.timestamp_i = bias_sample_times[i-1];
        bias_constraint.timestamp_j = bias_sample_times[i];
        
        std::pair<std::vector<int>, std::vector<int>> param_index_overlap; // this scheme wont have parameter overlap,
                                                                           // so keep this empty
        ceres::CostFunction* r_gyro_bias = new BiasWalkResidual<3>(bias_constraint.timestamp_i, bias_constraint.timestamp_j, 
          gyro_bias_sqrt_W_rate_, param_index_overlap, gyro_bias_evaluator_);
        ceres::CostFunction* r_accel_bias = new BiasWalkResidual<3>(bias_constraint.timestamp_i, bias_constraint.timestamp_j, 
          accel_bias_sqrt_W_rate_, param_index_overlap, accel_bias_evaluator_);

        // save off most recent bias walk residuals for updating as estimator moves forward in time
        if(i == bias_sample_times.size() - 1)
        {
          latest_gyro_bias_const_resid_ = static_cast<BiasWalkResidual<3>*>(r_gyro_bias);
          latest_accel_bias_const_resid_ = static_cast<BiasWalkResidual<3>*>(r_accel_bias);
        }
        
        std::vector<double*> r_gyro_params;
        r_gyro_params.push_back(gyro_bias_const_data_->at(i-1).data());
        r_gyro_params.push_back(gyro_bias_const_data_->at(i).data());

        std::vector<double*> r_accel_params;
        r_accel_params.push_back(accel_bias_const_data_->at(i-1).data());
        r_accel_params.push_back(accel_bias_const_data_->at(i).data());

        bias_constraint.gyro_resid_block_id = problem_->AddResidualBlock(r_gyro_bias, nullptr, r_gyro_params);
        bias_constraint.accel_resid_block_id = problem_->AddResidualBlock(r_accel_bias, nullptr, r_accel_params);
        bias_constraints.push_back(bias_constraint);
      }
      imu_manager_->add_bias_constraints(bias_constraints);
    }

    // create residuals for all imu measurements received up to this point
    // (and delete imu measurements that arrived before the first keyframe)
    std::vector<ImuMeasurement>& measurements = imu_manager_->get_measurements();
    std::vector<ImuMeasurement>::iterator iter = measurements.begin();
    while(iter != measurements.end())
    {
      if(iter->timestamp > start_time)
      {
        iter->resid_block_id = add_imu_measurement_to_problem(iter->gyro, iter->accel, iter->timestamp);
        ++iter;
      }
      else iter = measurements.erase(iter);
    }

    // run initialization procedure?

    current_measurement_time_ = imu_manager_->get_measurements().size() ? 
                                  std::max({current_frame_time_, imu_manager_->get_measurements().back().timestamp})
                                  : current_frame_time_;
    initialized_ = true;
  }

  ceres::ResidualBlockId add_imu_measurement_to_problem(Eigen::Vector3d const& gyro, Eigen::Vector3d const& accel, double t)
  {
    ceres::CostFunction* r_imu = new ImuResidual<7>((Vector6d() << gyro, accel).finished(), t, est_params_.gravity, imu_sqrt_W_, 
      state_evaluator_, gyro_bias_evaluator_, accel_bias_evaluator_);

    std::vector<double*> r_params;
    int cp_index = spline_->get_i(t);
    for(int ii = 0; ii < spline_->get_order(); ++ii)
      r_params.push_back(ctrl_pts_->at(cp_index + 1 + ii).data());
    if(est_params_.use_bias_splines)
    {
      int gyro_bias_cp_index = gyro_bias_spline_->get_i(t);
      for(int ii = 0; ii < gyro_bias_spline_->get_order(); ++ii)
        r_params.push_back(gyro_bias_ctrl_pts_->at(gyro_bias_cp_index + 1 + ii).data());

      int accel_bias_cp_index = accel_bias_spline_->get_i(t);
      for(int ii = 0; ii < accel_bias_spline_->get_order(); ++ii)
        r_params.push_back(accel_bias_ctrl_pts_->at(accel_bias_cp_index + 1 + ii).data());
    }
    else
    {
      int gyro_bias_const_index = gyro_bias_const_->get_index(t);
      r_params.push_back(gyro_bias_const_data_->at(gyro_bias_const_index).data());

      int accel_bias_const_index = accel_bias_const_->get_index(t);
      r_params.push_back(accel_bias_const_data_->at(accel_bias_const_index).data());
    }

    return problem_->AddResidualBlock(r_imu, nullptr, r_params);
  }

  void step_forward(double t, bool new_keyframe)
  {
    // update current time
    bool time_updated = false;
    if(t > current_measurement_time_)
    {
      current_measurement_time_ = t;
      time_updated = true;
    }

    // check if new control points are needed
    while(!spline_->get_time_range().valid(t))
    {
      // initialize new control point at same location as previous control point
      // TODO: constant velocity initialization?
      spline_->add_ctrl_pt(SE3T(new double[7]{ctrl_pts_->back().data()[0], ctrl_pts_->back().data()[1],
                                              ctrl_pts_->back().data()[2], ctrl_pts_->back().data()[3],
                                              ctrl_pts_->back().data()[4], ctrl_pts_->back().data()[5],
                                              ctrl_pts_->back().data()[6]}));
      problem_->AddParameterBlock(ctrl_pts_->back().data(), 7, new LieParameterization<typename SE3T::NonmapT>());
      param_ordering_->AddElementToGroup(ctrl_pts_->back().data(), 1);
    }

    // check if new bias parameters are needed
    if(est_params_.use_bias_splines)
    {
      while(!gyro_bias_spline_->get_time_range().valid(t))
      {
        gyro_bias_spline_->add_ctrl_pt(Eigen::Map<Eigen::Vector3d>(new double[3]{gyro_bias_ctrl_pts_->back().data()[0],
                                                                                 gyro_bias_ctrl_pts_->back().data()[1],
                                                                                 gyro_bias_ctrl_pts_->back().data()[2]}));
        problem_->AddParameterBlock(gyro_bias_ctrl_pts_->back().data(), 3);
        param_ordering_->AddElementToGroup(gyro_bias_ctrl_pts_->back().data(), 2);
        
        accel_bias_spline_->add_ctrl_pt(Eigen::Map<Eigen::Vector3d>(new double[3]{accel_bias_ctrl_pts_->back().data()[0],
                                                                                  accel_bias_ctrl_pts_->back().data()[1],
                                                                                  accel_bias_ctrl_pts_->back().data()[2]}));
        problem_->AddParameterBlock(accel_bias_ctrl_pts_->back().data(), 3);
        param_ordering_->AddElementToGroup(accel_bias_ctrl_pts_->back().data(), 3);
      }

      // add new bias constraints as necessary
      std::vector<BiasConstraint> bias_constraints;
      double last_bias_constraint_time = imu_manager_->get_bias_constraints().back().timestamp_i;
      for(double bias_sample_time = last_bias_constraint_time + est_params_.bias_spline_sample_period; 
        bias_sample_time < t; bias_sample_time += est_params_.bias_spline_sample_period)
      {
        BiasConstraint bias_constraint;
        bias_constraint.timestamp_i = bias_sample_time;
        bias_constraint.timestamp_j = -1.0; // this will not be used

        ceres::CostFunction* r_gyro_bias = new BiasVelocityResidual<3>(bias_sample_time, gyro_bias_sqrt_W_rate_, gyro_bias_evaluator_);
        ceres::CostFunction* r_accel_bias = new BiasVelocityResidual<3>(bias_sample_time, accel_bias_sqrt_W_rate_, accel_bias_evaluator_);

        std::vector<double*> r_gyro_params;
        int gyro_bias_cp_index = gyro_bias_spline_->get_i(bias_sample_time);
        for(int ii = 0; ii < gyro_bias_spline_->get_order(); ++ii)
          r_gyro_params.push_back(gyro_bias_ctrl_pts_->at(gyro_bias_cp_index + 1 + ii).data());

        std::vector<double*> r_accel_params;
        int accel_bias_cp_index = accel_bias_spline_->get_i(bias_sample_time);
        for(int ii = 0; ii < accel_bias_spline_->get_order(); ++ii)
          r_accel_params.push_back(accel_bias_ctrl_pts_->at(accel_bias_cp_index + 1 + ii).data());

        bias_constraint.gyro_resid_block_id = problem_->AddResidualBlock(r_gyro_bias, nullptr, r_gyro_params);
        bias_constraint.accel_resid_block_id = problem_->AddResidualBlock(r_accel_bias, nullptr, r_accel_params);
        
        bias_constraints.push_back(bias_constraint);
      }
      imu_manager_->add_bias_constraints(bias_constraints);
    }
    else
    {
      gyro_bias_const_->update_most_recent_time(t);
      accel_bias_const_->update_most_recent_time(t);

      if(new_keyframe)
      {
        gyro_bias_const_->insert(Eigen::Map<Eigen::Vector3d>(new double[3]{gyro_bias_const_data_->back().data()[0],
                                                                           gyro_bias_const_data_->back().data()[1],
                                                                           gyro_bias_const_data_->back().data()[2]}), t);
        problem_->AddParameterBlock(gyro_bias_const_data_->back().data(), 3);
        param_ordering_->AddElementToGroup(gyro_bias_const_data_->back().data(), 2);

        accel_bias_const_->insert(Eigen::Map<Eigen::Vector3d>(new double[3]{accel_bias_const_data_->back().data()[0],
                                                                            accel_bias_const_data_->back().data()[1],
                                                                            accel_bias_const_data_->back().data()[2]}), t);
        problem_->AddParameterBlock(accel_bias_const_data_->back().data(), 3);
        param_ordering_->AddElementToGroup(accel_bias_const_data_->back().data(), 3);

        // add new bias constraint
        BiasConstraint bias_constraint;
        bias_constraint.timestamp_i = imu_manager_->get_bias_constraints().back().timestamp_j;
        bias_constraint.timestamp_j = (current_measurement_time_ + t)/2.0;

        std::pair<std::vector<int>, std::vector<int>> param_index_overlap; // this scheme wont have parameter overlap,
                                                                           // so keep this empty
        ceres::CostFunction* r_gyro_bias = new BiasWalkResidual<3>(bias_constraint.timestamp_i, bias_constraint.timestamp_j, 
          gyro_bias_sqrt_W_rate_, param_index_overlap, gyro_bias_evaluator_);
        ceres::CostFunction* r_accel_bias = new BiasWalkResidual<3>(bias_constraint.timestamp_i, bias_constraint.timestamp_j, 
          accel_bias_sqrt_W_rate_, param_index_overlap, accel_bias_evaluator_);

        latest_gyro_bias_const_resid_ = static_cast<BiasWalkResidual<3>*>(r_gyro_bias);
        latest_accel_bias_const_resid_ = static_cast<BiasWalkResidual<3>*>(r_accel_bias);
        
        std::vector<double*> r_gyro_params;
        r_gyro_params.push_back(gyro_bias_const_data_->at(gyro_bias_const_data_->size()-2).data());
        r_gyro_params.push_back(gyro_bias_const_data_->back().data());

        std::vector<double*> r_accel_params;
        r_accel_params.push_back(accel_bias_const_data_->at(accel_bias_const_data_->size()-2).data());
        r_accel_params.push_back(accel_bias_const_data_->back().data());

        bias_constraint.gyro_resid_block_id = problem_->AddResidualBlock(r_gyro_bias, nullptr, r_gyro_params);
        bias_constraint.accel_resid_block_id = problem_->AddResidualBlock(r_accel_bias, nullptr, r_accel_params);
        imu_manager_->add_bias_constraint(bias_constraint);

        // imu measurements that arrived before this keyframe have wrong parameter blocks. Fix this
        if(imu_manager_->get_measurements().size())
        {
          int imu_meas_index = imu_manager_->get_measurements().size() - 1;
          while(imu_manager_->get_measurements()[imu_meas_index].timestamp > t)
          {
            // delete old residual block
            problem_->RemoveResidualBlock(imu_manager_->get_measurements()[imu_meas_index].resid_block_id);

            // add new updated residual block
            imu_manager_->get_measurements()[imu_meas_index].resid_block_id = 
              add_imu_measurement_to_problem(imu_manager_->get_measurements()[imu_meas_index].gyro, 
              imu_manager_->get_measurements()[imu_meas_index].accel, 
              imu_manager_->get_measurements()[imu_meas_index].timestamp);

            --imu_meas_index;
          }
        }
      }
      else if(time_updated)
      {
        // update last bias constraint time to be halfway between current time and previous keyframe time
        BiasConstraint& last_bias_constraint = imu_manager_->get_bias_constraints().back();
        last_bias_constraint.timestamp_j = (current_measurement_time_ + (--active_keyframes_.end())->second)/2.0;

        latest_gyro_bias_const_resid_->update_t2(last_bias_constraint.timestamp_j);
        latest_accel_bias_const_resid_->update_t2(last_bias_constraint.timestamp_j);
      }
    }
  }

  void solve()
  {
    // only run solver if the estimator is initialized
    if(!initialized_) return;

    // need to preevaluate spline pose at all anchor keyframe times
    // and all active keyframe times
    std::set<int> anchor_frames;
    feature_manager_->get_anchor_keyframes(active_keyframes_.begin()->first, anchor_frames);

    // create a map from the frame id to the preevaluation time index
    std::map<int, int> pre_eval_map;
    std::vector<double> pre_eval_times;
    for(int const& frame_id : anchor_frames)
    {
      pre_eval_times.push_back(keyframe_history_[frame_id]);
      pre_eval_map[frame_id] = pre_eval_times.size() - 1;
    }
    for(auto const& keyframe_it : active_keyframes_)
    {
      pre_eval_times.push_back(keyframe_it.second);
      pre_eval_map[keyframe_it.first] = pre_eval_times.size() - 1;
    }
    if(!current_is_keyframe_)
    {
      pre_eval_times.push_back(current_frame_time_);
      pre_eval_map[current_frame_id_] = pre_eval_times.size() - 1;
    }

    // tell state evaluator and pose eval callback where to evaluate the spline
    state_evaluator_->update_pre_eval_map(pre_eval_map);
    pose_eval_callback_->update_eval_times(pre_eval_times);

    ceres::Solver::Options solver_options;
    solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solver_options.minimizer_progress_to_stdout = true;
    solver_options.num_threads = 1;
    solver_options.max_num_iterations = 100;
    solver_options.check_gradients = false;
    solver_options.linear_solver_ordering = param_ordering_;

    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, problem_.get(), &summary);

    std::cout << summary.FullReport() << "\n";
  }

  void get_current_state(lie_groups::SE3d* T = nullptr, Vector6d* twist = nullptr)
  {
    if(T != nullptr)
      *T = state_evaluator_->eval_pose(current_measurement_time_);
    if(twist != nullptr)
      *twist = state_evaluator_->eval_twist(current_measurement_time_);
  }

  void get_current_bias(Eigen::Vector3d& gyro_bias, Eigen::Vector3d& accel_bias)
  {
    gyro_bias = gyro_bias_evaluator_->eval_bias(current_measurement_time_);
    accel_bias = accel_bias_evaluator_->eval_bias(current_measurement_time_);
  }

  void get_current_pointcloud(std::vector<Eigen::Vector3d>& points)
  {
    
  }

  std::shared_ptr<SplineT> get_spline()
  {
    return spline_;
  }

  std::shared_ptr<SE3SplineStateEvaluator<SplineT>> get_state_evaluator()
  {
    return state_evaluator_;
  }

  std::shared_ptr<BiasEvaluator<3>> get_gyro_bias_evaluator()
  {
    return gyro_bias_evaluator_;
  }

  std::shared_ptr<BiasEvaluator<3>> get_accel_bias_evaluator()
  {
    return accel_bias_evaluator_;
  }

private:

  bool frame_in_window(int frame_id)
  {
    return active_keyframes_.count(frame_id);
  }

  EstimatorParams est_params_;

  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<std::vector<SE3T>> ctrl_pts_;

  // these will be used if est_params_.use_bias_splines == true
  std::shared_ptr<BiasSplineT> gyro_bias_spline_;
  std::shared_ptr<BiasSplineT> accel_bias_spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector3d>>> gyro_bias_ctrl_pts_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector3d>>> accel_bias_ctrl_pts_;
  // otherwise these will be used
  std::shared_ptr<BiasConstT> gyro_bias_const_;
  std::shared_ptr<BiasConstT> accel_bias_const_;
  std::shared_ptr<std::deque<Eigen::Map<Eigen::Vector3d>>> gyro_bias_const_data_;
  std::shared_ptr<std::deque<Eigen::Map<Eigen::Vector3d>>> accel_bias_const_data_;
  // need to hold onto these to update bias walk eval time
  BiasWalkResidual<3>* latest_gyro_bias_const_resid_;
  BiasWalkResidual<3>* latest_accel_bias_const_resid_;

  std::shared_ptr<SE3SplineStateEvaluator<SplineT>> state_evaluator_;
  std::shared_ptr<BiasEvaluator<3>> gyro_bias_evaluator_;
  std::shared_ptr<BiasEvaluator<3>> accel_bias_evaluator_;

  std::unique_ptr<FeatureManager> feature_manager_;
  std::unique_ptr<ImuManager> imu_manager_;

  Matrix6d imu_sqrt_W_;
  Eigen::Matrix2d image_sqrt_W_;
  Eigen::Matrix3d gyro_bias_sqrt_W_rate_;
  Eigen::Matrix3d accel_bias_sqrt_W_rate_;

  lie_groups::SE3d T_bc_; // transformation from imu frame to camera frame
  double imu_cam_time_offset_;

  bool initialized_;
  std::unique_ptr<ceres::Problem> problem_;
  std::unique_ptr<SplinePoseEvalCallback<SplineT>> pose_eval_callback_; // this allows us to preevaluate the spline
                                                                        // at the keyframe times for use in the 
                                                                        // feature reprojection residuals

  // add parameter ordering to properly leverage problem sparsity
  // 0: feature inverse depths
  // 1: SE(3) spline control points
  // 2: gyro bias control points
  // 3: accel bias control points
  std::shared_ptr<ceres::ParameterBlockOrdering> param_ordering_;

  int current_frame_id_;
  double current_frame_time_;
  bool current_is_keyframe_;

  // timestamp of most recent measurement
  double current_measurement_time_;

  std::map<int, double> keyframe_history_;
  std::map<int, double> active_keyframes_;
  bool last_was_keyframe_;
  int last_frame_id_;
  double last_frame_time_;
  
};

} // namespace estimator