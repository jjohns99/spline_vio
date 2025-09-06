#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

#include <boost/filesystem.hpp>

#include <Eigen/Dense>

#include "yaml-cpp/yaml.h"

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/sonxrn.hpp"
#include "sim/sim_params.h"
#include "sim/sim_tracker.h"
#include "utils/multivariate_gaussian.hpp"
#include "utils/sinusoid.h"
#include "utils/line.h"

#include "estimator/se3_spline_estimator.hpp"
#include "estimator/managers/frame.h"
#include "estimator/estimator_params.h"
#include "spline/lie_spline.hpp"
#include "spline/sonxrn_spline.hpp"
#include "estimator/evaluators/state_evaluator.h"
#include "estimator/evaluators/bias_evaluator.h"

using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;
using vec6 = Eigen::Matrix<double, 6, 1>;
using mat2 = Eigen::Matrix<double, 2, 2>;
using mat3 = Eigen::Matrix<double, 3, 3>;
using mat4 = Eigen::Matrix<double, 4, 4>;
using mat6 = Eigen::Matrix<double, 6, 6>;
using so3 = lie_groups::SO3d;
using se3 = lie_groups::SE3d;

using SplineT = spline::LieSpline<lie_groups::Map<se3>>;
// using SplineT = spline::SOnxRnSpline<lie_groups::Map<lie_groups::SO3xR3d>>;

using namespace sim;

int main()
{
  srand((unsigned)time(NULL));

  // load parameters
  YAML::Node yaml = YAML::LoadFile("../params/sim.yaml");

  SimParams sim_params;

  // feature parameters
  sim_params.num_features_per_wall = yaml["num_features_per_wall"].as<int>();
  sim_params.wall_height = yaml["wall_height"].as<double>();
  sim_params.wall_width = yaml["wall_width"].as<double>();
  
  // IMU trajectory parameters
  sim_params.trajectory_radius = yaml["trajectory_radius"].as<double>();
  sim_params.trajectory_period = yaml["trajectory_period"].as<double>();
  sim_params.height_offset = yaml["height_offset"].as<double>();
  sim_params.height_amplitude = yaml["height_amplitude"].as<double>();
  sim_params.height_period = yaml["height_period"].as<double>();
  sim_params.roll_amplitude = yaml["roll_amplitude"].as<double>();
  sim_params.roll_period = yaml["roll_period"].as<double>();
  sim_params.pitch_amplitude = yaml["pitch_amplitude"].as<double>();
  sim_params.pitch_period = yaml["pitch_period"].as<double>();

  // IMU parameters
  sim_params.imu_frequency = yaml["imu_frequency"].as<double>();
  sim_params.gyro_stdev = yaml["gyro_stdev"].as<double>();
  sim_params.accel_stdev = yaml["accel_stdev"].as<double>();
  sim_params.gyro_walk_stdev = yaml["gyro_walk_stdev"].as<double>();
  sim_params.accel_walk_stdev = yaml["accel_walk_stdev"].as<double>();
  sim_params.g = yaml["g"].as<double>();

  // camera parameters
  sim_params.camera_frequency = yaml["camera_frequency"].as<double>();
  sim_params.feature_stdev = yaml["feature_stdev"].as<double>();
  sim_params.fx = yaml["fx"].as<double>();
  sim_params.fy = yaml["fy"].as<double>();
  sim_params.cx = yaml["cx"].as<double>();
  sim_params.cy = yaml["cy"].as<double>();
  sim_params.image_height = yaml["image_height"].as<double>();
  sim_params.image_width = yaml["image_width"].as<double>();
  sim_params.keyframe_frequency = yaml["keyframe_frequency"].as<int>();

  // camera-IMU extrinsics
  std::vector<double> T_bc_vec = yaml["T_bc"].as<std::vector<double>>();
  sim_params.T_bc = se3((mat4() << T_bc_vec[0], T_bc_vec[1], T_bc_vec[2], T_bc_vec[3],
                                   T_bc_vec[4], T_bc_vec[5], T_bc_vec[6], T_bc_vec[7],
                                   T_bc_vec[8], T_bc_vec[9], T_bc_vec[10], T_bc_vec[11],
                                   T_bc_vec[12], T_bc_vec[13], T_bc_vec[14], T_bc_vec[15]).finished());
  sim_params.imu_cam_time_offset = yaml["imu_cam_time_offset"].as<double>();

  // sim parameters
  sim_params.sim_end_time = yaml["sim_end_time"].as<double>();
  sim_params.sim_period = yaml["sim_period"].as<double>();

  // initial biases
  std::vector<double> gyro_bias_init_vec = yaml["gyro_bias_init"].as<std::vector<double>>();
  std::vector<double> accel_bias_init_vec = yaml["accel_bias_init"].as<std::vector<double>>();
  vec3 gyro_bias_init = (vec3() << gyro_bias_init_vec[0], gyro_bias_init_vec[1], gyro_bias_init_vec[2]).finished();
  vec3 accel_bias_init = (vec3() << accel_bias_init_vec[0], accel_bias_init_vec[1], accel_bias_init_vec[2]).finished();

  // estimator parameters
  estimator::EstimatorParams est_params;
  est_params.num_keyframes_in_window = yaml["num_keyframes_in_window"].as<int>();
  est_params.minimum_keyframes_for_feature_inclusion = yaml["minimum_keyframes_for_feature_inclusion"].as<int>();
  est_params.gravity = sim_params.g;
  est_params.spline_k = yaml["spline_k"].as<int>();
  est_params.spline_dt = yaml["spline_dt"].as<double>();
  est_params.use_bias_splines = yaml["use_bias_splines"].as<bool>();
  est_params.bias_spline_k = yaml["bias_spline_k"].as<int>();
  est_params.bias_spline_dt = yaml["bias_spline_dt"].as<double>();
  est_params.bias_spline_sample_period = yaml["bias_spline_sample_period"].as<double>();

  // logging parameters
  sim_params.spline_sample_period = yaml["spline_sample_period"].as<double>();
  sim_params.log_results = yaml["log_results"].as<bool>();
  sim_params.log_directory = yaml["log_directory"].as<std::string>();

  mat3 cam_mat = (mat3() << sim_params.fx, 0.0, sim_params.cx,
                            0.0, sim_params.fy, sim_params.cy,
                            0.0,           0.0,           1.0).finished();

  // create features
  std::vector<vec3> features;
  create_random_features(sim_params.num_features_per_wall, sim_params.wall_height, 
    sim_params.wall_width, features);

  // create feature tracker
  SimTracker feature_tracker = SimTracker(est_params.num_keyframes_in_window, est_params.minimum_keyframes_for_feature_inclusion, cam_mat);

  // create motion parameters
  utils::Sinusoid x_motion = utils::Sinusoid(1.0/sim_params.trajectory_period, sim_params.trajectory_radius, M_PI/2.0, 0.0);
  utils::Sinusoid y_motion = utils::Sinusoid(1.0/sim_params.trajectory_period, sim_params.trajectory_radius, 0.0, 0.0);
  utils::Sinusoid z_motion = utils::Sinusoid(1.0/sim_params.height_period, sim_params.height_amplitude, 0.0, sim_params.height_offset);
  utils::Sinusoid phi_motion = utils::Sinusoid(1.0/sim_params.roll_period, sim_params.roll_amplitude, 0.0, 0.0);
  utils::Sinusoid theta_motion = utils::Sinusoid(1.0/sim_params.pitch_period, sim_params.pitch_amplitude, 0.0, 0.0);
  utils::Line psi_motion = utils::Line(2.0*M_PI/sim_params.trajectory_period, 0.0, true);

  // imu noise
  mat3 sigma_gyro = std::pow(sim_params.gyro_stdev, 2.0) * mat3::Identity();
  mat3 sigma_accel = std::pow(sim_params.accel_stdev, 2.0) * mat3::Identity();
  mat3 sigma_gyro_walk = std::pow(sim_params.gyro_walk_stdev, 2.0) * mat3::Identity();
  mat3 sigma_accel_walk = std::pow(sim_params.accel_walk_stdev, 2.0) * mat3::Identity();
  
  utils::MultivariateGaussian<3> gyro_dist(vec3::Zero(), sigma_gyro);
  utils::MultivariateGaussian<3> accel_dist(vec3::Zero(), sigma_accel);
  utils::MultivariateGaussian<3> gyro_walk_dist(vec3::Zero(), sigma_gyro_walk);
  utils::MultivariateGaussian<3> accel_walk_dist(vec3::Zero(), sigma_accel_walk);

  // camera noise
  mat2 sigma_cam = std::pow(sim_params.feature_stdev, 2.0) * mat2::Identity();

  utils::MultivariateGaussian<2> cam_dist(vec2::Zero(), sigma_cam);

  // initialize estimator
  std::unique_ptr<estimator::SE3SplineEstimator<SplineT>> estimator(new estimator::SE3SplineEstimator<SplineT>(est_params));
  estimator->set_imu_extrinsics(sim_params.T_bc, sim_params.imu_cam_time_offset);
  estimator->set_imu_noise(sigma_gyro, sigma_accel, sigma_gyro_walk, sigma_accel_walk);
  estimator->set_cam_noise(sigma_cam, cam_mat);

  // create truth vectors
  std::vector<double> t_truth;
  std::vector<se3> Tib_truth;
  std::vector<vec6> twist_bi_b_truth;
  std::vector<vec3> gyro_bias_truth;
  std::vector<vec3> accel_bias_truth;

  // create measurement vectors
  std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>> images;
  std::vector<std::pair<double, vec6>> imu_measurements;

  // add initial biases
  gyro_bias_truth.push_back(gyro_bias_init);
  accel_bias_truth.push_back(accel_bias_init);

  // last measurement times
  double last_imu_time = -10.0;
  double last_cam_time = -10.0;

  int image_frame_id = 0;

  // start simulation
  for(double sim_time = 0.0; sim_time < sim_params.sim_end_time; sim_time += sim_params.sim_period)
  {
    // sample zeroth derivative
    double x = x_motion.sample(sim_time);
    double y = y_motion.sample(sim_time);
    double z = z_motion.sample(sim_time);
    double phi = phi_motion.sample(sim_time);
    double theta = theta_motion.sample(sim_time);
    double psi = psi_motion.sample(sim_time);

    // sample first derivative
    double xdot = x_motion.sample_d1(sim_time);
    double ydot = y_motion.sample_d1(sim_time);
    double zdot = z_motion.sample_d1(sim_time);
    double phidot = phi_motion.sample_d1(sim_time);
    double thetadot = theta_motion.sample_d1(sim_time);
    double psidot = psi_motion.sample_d1(sim_time);

    // form pose and twist
    so3 R_flip = so3(0.0, -M_PI / 2.0, M_PI/2.0);
    se3 Tib = se3(so3(phi, theta, psi) * R_flip.inverse(), (vec3() << x, y, z).finished()).inverse();
    vec6 twist_bi_b = (vec6() << Tib.rotation() * (vec3() << xdot, ydot, zdot).finished(), 
                                 R_flip * (vec3() << phidot - std::sin(theta)*psidot,
                                                     std::cos(phi)*thetadot + std::sin(phi)*std::cos(theta)*psidot,
                                                     -std::sin(phi)*thetadot + std::cos(phi)*std::cos(theta)*psidot).finished()
                      ).finished();
    
    // update biases
    vec3 gyro_bias = gyro_bias_truth.back() + sim_params.sim_period * gyro_walk_dist.sample();
    vec3 accel_bias = accel_bias_truth.back() + sim_params.sim_period * accel_walk_dist.sample();
    
    // simulate imu measurement
    if(sim_time - last_imu_time >= 1.0/sim_params.imu_frequency - 1e-6)
    {
      vec3 z_gyro = twist_bi_b.tail<3>() + gyro_bias + gyro_dist.sample();

      vec3 a_bi_i = (vec3() << x_motion.sample(sim_time, std::vector<int>{2})[0], 
                               y_motion.sample(sim_time, std::vector<int>{2})[0], 
                               z_motion.sample(sim_time, std::vector<int>{2})[0]).finished();
      vec3 z_accel = Tib.rotation() * (a_bi_i - sim_params.g * (vec3() << 0.0, 0.0, 1.0).finished()) + accel_bias + accel_dist.sample();

      estimator->new_imu_measurement(z_gyro, z_accel, sim_time - sim_params.imu_cam_time_offset);
      imu_measurements.push_back(std::make_pair(sim_time, (vec6() << z_gyro, z_accel).finished()));
    
      last_imu_time = sim_time;
    }

    // simulate camera
    if(sim_time - last_cam_time >= 1.0/sim_params.camera_frequency - 1e-6)
    {
      se3 Tic = sim_params.T_bc * Tib;

      std::vector<std::pair<int, vec2>> image_features;
      for(int i = 0; i < features.size(); ++i)
      {
        vec3 feat_c = Tic * features[i];
        if(feat_c(2) < 0.0) continue;
        vec2 z_pix = (cam_mat * (feat_c / feat_c(2))).head<2>() + cam_dist.sample();
        if(z_pix(0) >= 0.0 && z_pix(0) <= sim_params.image_width && z_pix(1) >= 0.0 && z_pix(1) <= sim_params.image_height)
          image_features.push_back(std::make_pair(i, z_pix));
      }

      // run feature tracker
      bool new_keyframe = !(image_frame_id % sim_params.keyframe_frequency);
      estimator::Frame est_frame = feature_tracker.update(image_features, image_frame_id++, sim_time, new_keyframe);

      // pass to estimator
      estimator->new_image_frame(est_frame);

      // run estimator
      if(new_keyframe) estimator->solve();

      // TODO: for plotting, can either grab current estimate at each timestamp or sample the spline all the way through at end

      images.push_back(std::make_pair(sim_time, image_features));
      last_cam_time = sim_time;
    }

    // run estimator

    // collect results

    // save data
    t_truth.push_back(sim_time);
    Tib_truth.push_back(Tib);
    twist_bi_b_truth.push_back(twist_bi_b);
    gyro_bias_truth.push_back(gyro_bias);
    accel_bias_truth.push_back(accel_bias);
  }

  // sample the final estimated spline
  std::vector<double> spline_time;
  std::vector<se3> spline_pose;
  std::vector<vec6> spline_twist;
  std::vector<vec3> spline_gyro_bias, spline_accel_bias;
  std::vector<vec6> spline_imu;
  double sample_start_time = estimator->get_spline()->get_time_range().start;
  std::shared_ptr<estimator::StateEvaluator<7>> state_eval = estimator->get_state_evaluator();
  std::shared_ptr<estimator::BiasEvaluator<3>> gyro_bias_eval = estimator->get_gyro_bias_evaluator();
  std::shared_ptr<estimator::BiasEvaluator<3>> accel_bias_eval = estimator->get_accel_bias_evaluator();
  // transform from initial spline frame to initial body frame so that spline can be compared to truth
  se3 init_pose = Tib_truth[0] * state_eval->eval_pose(sample_start_time).inverse();
  for(double sample_time = sample_start_time; sample_time < sim_params.sim_end_time; sample_time += sim_params.spline_sample_period)
  {
    spline_time.push_back(sample_time);
    spline_pose.push_back(init_pose * state_eval->eval_pose(sample_time));
    spline_twist.push_back(state_eval->eval_twist(sample_time));
    spline_gyro_bias.push_back(gyro_bias_eval->eval_bias(sample_time));
    spline_accel_bias.push_back(accel_bias_eval->eval_bias(sample_time));
    
    // evaluate estimated imu measurement
    vec3 gyro_est = state_eval->eval_angvel(sample_time) + gyro_bias_eval->eval_bias(sample_time);
    vec3 accel_est = state_eval->eval_acc(sample_time) - sim_params.g * state_eval->eval_rotation(sample_time).matrix().col(2) + accel_bias_eval->eval_bias(sample_time);
    spline_imu.push_back((vec6() << gyro_est, accel_est).finished());
  }

  // write data to file
  if(sim_params.log_results)
  {
    boost::filesystem::path dir(sim_params.log_directory);
    if(!boost::filesystem::exists(dir))
    {
      std::cout << "Creating folder " << sim_params.log_directory << "\n";
      if(!boost::filesystem::create_directory(sim_params.log_directory))
        std::cout << "Couldn't create the folder!\n";
    }

    // truth data
    std::ofstream truth_file(sim_params.log_directory + "truth.txt");
    for(int i = 0; i < t_truth.size(); ++i)
    {
      vec3 p_bi_i = Tib_truth[i].inverse().translation();
      vec3 rib = Tib_truth[i].rotation().Log();
      truth_file << t_truth[i] << " " << p_bi_i(0) << " " << p_bi_i(1) << " " << p_bi_i(2) << " " << rib(0) << " " << rib(1) << " " << rib(2) << " "
        << twist_bi_b_truth[i](0) << " " << twist_bi_b_truth[i](1) << " " << twist_bi_b_truth[i](2) << " " << twist_bi_b_truth[i](3) << " " << twist_bi_b_truth[i](4) << " " << twist_bi_b_truth[i](5) << " "
        << gyro_bias_truth[i+1](0) << " " << gyro_bias_truth[i+1](1) << " " << gyro_bias_truth[i+1](2) << " " << accel_bias_truth[i+1](0) << " " << accel_bias_truth[i+1](1) << " " << accel_bias_truth[i+1](2) << "\n";
    }

    // estimated spline data
    std::ofstream spline_file(sim_params.log_directory + "spline.txt");
    for(int i = 0; i < spline_time.size(); ++i)
    {
      vec3 p_bi_i = spline_pose[i].inverse().translation();
      vec3 rib = spline_pose[i].rotation().Log();
      spline_file << spline_time[i] << " " << p_bi_i(0) << " " << p_bi_i(1) << " " << p_bi_i(2) << " " << rib(0) << " " << rib(1) << " " << rib(2) << " "
        << spline_twist[i](0) << " " << spline_twist[i](1) << " " << spline_twist[i](2) << " " << spline_twist[i](3) << " " << spline_twist[i](4) << " " << spline_twist[i](5) << " "
        << spline_gyro_bias[i](0) << " " << spline_gyro_bias[i](1) << " " << spline_gyro_bias[i](2) << " " << spline_accel_bias[i](0) << " " << spline_accel_bias[i](1) << " " << spline_accel_bias[i](2) << "\n";
    }

    // imu data
    std::ofstream imu_file(sim_params.log_directory + "imu.txt");
    for(const auto& meas : imu_measurements)
    {
      imu_file << meas.first << " " << meas.second(0) << " " << meas.second(1) << " " << meas.second(2) << " " << meas.second(3) << " " << meas.second(4) << " " << meas.second(5) << "\n";
    }

    // estimated imu data
    std::ofstream est_imu_file(sim_params.log_directory + "est_imu.txt");
    for(int i = 0; i < spline_time.size(); ++i)
    {
      est_imu_file << spline_time[i] << " " << spline_imu[i](0) << " " << spline_imu[i](1) << " " << spline_imu[i](2) << " " << spline_imu[i](3) << " " << spline_imu[i](4) << " " << spline_imu[i](5) << "\n"; 
    }

    // image data
    std::ofstream image_file(sim_params.log_directory + "images.txt");
    for(auto const& im : images)
    {
      image_file << im.first << "\n";
      for(auto const& feat : im.second)
      {
        image_file << feat.first << " " << feat.second(0) << " " << feat.second(1) << "\n";
      }
      image_file << "\n";
    }

    // features
    std::ofstream feature_file(sim_params.log_directory + "features.txt");
    for(auto const& feat : features)
    {
      feature_file << feat(0) << " " << feat(1) << " " << feat(2) << "\n";
    }
  }

  return 0;
}