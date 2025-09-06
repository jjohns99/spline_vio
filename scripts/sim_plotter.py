import numpy as np
import argparse
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation

def plot_coordinate_axes(ax, t, R):
  qx = ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,0), R.item(1,0), R.item(2,0), length=0.3, color='r')
  qy = ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,1), R.item(1,1), R.item(2,1), length=0.3, color='g')
  qz = ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,2), R.item(1,2), R.item(2,2), length=0.3, color='b')
  return qx, qy, qz

def plot_feature_lines(ax, pos, image, features):
  lines = []
  for i, _ in image:
    lines.append(ax.plot([pos[0], features[i][0]], [pos[1], features[i][1]], [pos[2], features[i][2]], color='g'))
  return lines

def get_current_image(t, images):
  it = 0
  while it < len(images) and images[it][0] < t:
    it += 1
  return images[it-1][1]

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--animate', action='store_true')
  parser.set_defaults(animate=False)
  arguments = parser.parse_args()
  animate = arguments.animate

  directory = "../data/sim/"
  save_figs = True

  truth_data = np.loadtxt(directory + "truth.txt", dtype=float)

  t = truth_data[:,0]
  x = truth_data[:,1]
  y = truth_data[:,2]
  z = truth_data[:,3]
  r0 = truth_data[:,4]
  r1 = truth_data[:,5]
  r2 = truth_data[:,6]
  v0 = truth_data[:,7]
  v1 = truth_data[:,8]
  v2 = truth_data[:,9]
  om0 = truth_data[:,10]
  om1 = truth_data[:,11]
  om2 = truth_data[:,12]
  gb0 = truth_data[:,13]
  gb1 = truth_data[:,14]
  gb2 = truth_data[:,15]
  ab0 = truth_data[:,16]
  ab1 = truth_data[:,17]
  ab2 = truth_data[:,18]

  spline_data = np.loadtxt(directory + "spline.txt", dtype=float)

  t_spline = spline_data[:,0]
  x_spline = spline_data[:,1]
  y_spline = spline_data[:,2]
  z_spline = spline_data[:,3]
  r0_spline = spline_data[:,4]
  r1_spline = spline_data[:,5]
  r2_spline = spline_data[:,6]
  v0_spline = spline_data[:,7]
  v1_spline = spline_data[:,8]
  v2_spline = spline_data[:,9]
  om0_spline = spline_data[:,10]
  om1_spline = spline_data[:,11]
  om2_spline = spline_data[:,12]
  gb0_spline = spline_data[:,13]
  gb1_spline = spline_data[:,14]
  gb2_spline = spline_data[:,15]
  ab0_spline = spline_data[:,16]
  ab1_spline = spline_data[:,17]
  ab2_spline = spline_data[:,18]

  feature_data = np.loadtxt(directory + "features.txt", dtype=float)

  imu_data = np.loadtxt(directory + "imu.txt", dtype=float)

  t_imu = imu_data[:,0]
  gx_imu = imu_data[:,1]
  gy_imu = imu_data[:,2]
  gz_imu = imu_data[:,3]
  ax_imu = imu_data[:,4]
  ay_imu = imu_data[:,5]
  az_imu = imu_data[:,6]

  est_imu_data = np.loadtxt(directory + "est_imu.txt", dtype=float)

  t_est_imu = est_imu_data[:,0]
  gx_est_imu = est_imu_data[:,1]
  gy_est_imu = est_imu_data[:,2]
  gz_est_imu = est_imu_data[:,3]
  ax_est_imu = est_imu_data[:,4]
  ay_est_imu = est_imu_data[:,5]
  az_est_imu = est_imu_data[:,6]

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, x)
  ax[1].plot(t, y)
  ax[2].plot(t, z)
  ax[3].plot(t, r0)
  ax[4].plot(t, r1)
  ax[5].plot(t, r2)
  ax[0].plot(t_spline, x_spline)
  ax[1].plot(t_spline, y_spline)
  ax[2].plot(t_spline, z_spline)
  ax[3].plot(t_spline, r0_spline)
  ax[4].plot(t_spline, r1_spline)
  ax[5].plot(t_spline, r2_spline)
  ax[5].legend(["truth", "spline"])
  fig.suptitle("Pose")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, v0)
  ax[1].plot(t, v1)
  ax[2].plot(t, v2)
  ax[3].plot(t, om0)
  ax[4].plot(t, om1)
  ax[5].plot(t, om2)
  ax[0].plot(t_spline, v0_spline)
  ax[1].plot(t_spline, v1_spline)
  ax[2].plot(t_spline, v2_spline)
  ax[3].plot(t_spline, om0_spline)
  ax[4].plot(t_spline, om1_spline)
  ax[5].plot(t_spline, om2_spline)
  ax[5].legend(["truth", "spline"])
  fig.suptitle("Twist")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t_imu, gx_imu)
  ax[1].plot(t_imu, gy_imu)
  ax[2].plot(t_imu, gz_imu)
  ax[3].plot(t_imu, ax_imu)
  ax[4].plot(t_imu, ay_imu)
  ax[5].plot(t_imu, az_imu)
  ax[0].plot(t_est_imu, gx_est_imu)
  ax[1].plot(t_est_imu, gy_est_imu)
  ax[2].plot(t_est_imu, gz_est_imu)
  ax[3].plot(t_est_imu, ax_est_imu)
  ax[4].plot(t_est_imu, ay_est_imu)
  ax[5].plot(t_est_imu, az_est_imu)
  ax[5].legend(["truth", "est"])
  fig.suptitle("IMU")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, gb0)
  ax[1].plot(t, gb1)
  ax[2].plot(t, gb2)
  ax[3].plot(t, ab0)
  ax[4].plot(t, ab1)
  ax[5].plot(t, ab2)
  ax[0].plot(t_spline, gb0_spline)
  ax[1].plot(t_spline, gb1_spline)
  ax[2].plot(t_spline, gb2_spline)
  ax[3].plot(t_spline, ab0_spline)
  ax[4].plot(t_spline, ab1_spline)
  ax[5].plot(t_spline, ab2_spline)
  ax[5].legend(["truth", "est"])
  fig.suptitle("Bias")

  # read image data
  image_file = open(directory + "images.txt", "r")
  images = []
  line = image_file.readline()
  while line != "":
    image_time = float(line)

    features = []
    line = image_file.readline()
    while line != "\n":
      features.append((int(line.split()[0]), np.array([float(s) for s in line.split()[1:]])))
      line = image_file.readline()
    
    images.append((image_time, features))
    line = image_file.readline()

  image_file.close()

  if animate:
    plt.ion()
  
  fig3 = plt.figure()
  ax3 = fig3.add_subplot(111, projection='3d')
  ax3.scatter(feature_data[:,0], feature_data[:,1], feature_data[:,2])

  if animate:
    truth_traj, = ax3.plot([], [], [])
    qx, qy, qz = plot_coordinate_axes(ax3, np.zeros(3), np.eye(3))
    feature_lines = []

    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111)

    # TODO: get true image size
    ax2.set_xlim([0, 640])
    ax2.set_ylim([-480, 0])
    image_pix = ax2.scatter([], [])
    
    for i in range(len(t)):
      if(i % 50):
        continue

      trans = np.array([x[i], y[i], z[i]])
      R = Rotation.from_rotvec(np.array([r0[i], r1[i], r2[i]])).as_matrix().T

      ax3.collections.remove(qx)
      ax3.collections.remove(qy)
      ax3.collections.remove(qz)
      for feat_line in feature_lines:
        for feat_line_el in feat_line:
          ax3.lines.remove(feat_line_el)

      current_image = get_current_image(t[i], images)

      qx, qy, qz = plot_coordinate_axes(ax3, trans, R)
      feature_lines = plot_feature_lines(ax3, trans, current_image, feature_data)

      image_pix.set_offsets([pix[1]*np.array([1,-1]) for pix in current_image])

      truth_traj.set_data_3d(x[:i], y[:i], z[:i])
      fig3.canvas.draw()
      fig3.canvas.flush_events()
      fig2.canvas.draw()
      fig2.canvas.flush_events()
    
    plt.ioff()

  else:
    ax3.plot(x, y, z)
    ax3.plot(x_spline, y_spline, z_spline)
  

  plt.show()


if __name__ == "__main__":
  main()