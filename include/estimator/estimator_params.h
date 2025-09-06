#pragma once

namespace estimator
{

struct EstimatorParams
{
  int num_keyframes_in_window = 10;
  int minimum_keyframes_for_feature_inclusion = 2;
  double gravity = 9.805;

  int spline_k = 4;
  double spline_dt = 0.2;

  bool use_bias_splines = false;
  int bias_spline_k = 4;
  double bias_spline_dt = 1.0;
  double bias_spline_sample_period = 1.0; // frequency at which to create
                                          // bias walk residuals
};

} // namespace estimator