# 3D Error-State EKF for IMU, GNSS and LiDAR Fusion

A Python implementation of a 3D Error-State Extended Kalman Filter (ES-EKF) for estimating position, velocity and orientation from IMU measurements, with position corrections from GNSS and LiDAR.

The implementation uses a quaternion for orientation and a nine-dimensional error state for covariance estimation. It contains manually formulated motion and process-noise Jacobians, including a navigation-frame orientation error. IMU quaternion increments are applied on the right, while the estimated orientation corrections are applied on the left.

## Implementation

- **Nominal state:** position `p`, velocity `v`, and orientation quaternion `q = [qw, qx, qy, qz]`.
- **Prediction:** IMU specific force and angular velocity, with state Jacobian `F_j` and noise Jacobian `L_j`.
- **Correction:** sequential GNSS and LiDAR position measurements, Kalman gain, and quaternion error correction.
- **Uncertainty:** a nine-dimensional error state `[delta_p, delta_v, delta_theta]`, covariance propagation, and the standard simplified covariance update.
- **LiDAR alignment:** optional rotation matrix `C_li` and translation vector `t_i_li` for transforming supplied LiDAR position observations into the body frame.

## Requirements

- Python 3
- NumPy

## Usage

Download or clone this repository. The estimator is provided in `es_ekf.py`, with the quaternion-to-rotation-matrix function in `rotation_math.py`. It accepts **your own numerical sensor data**; no dataset is included.

The accompanying `main.py` loads measurements from a NumPy `.npz` file (or any suitable format) and saves the estimated states:

```bash
python main.py data/measurements.npz
```

The input file should contain `imu_t`, `imu_f`, `imu_w`, `gnss_t`, `gnss_positions`, `lidar_t`, `lidar_positions`, `p_init`, `v_init`, `q_init`, `P_init`, `var_imu_f`, `var_imu_w`, `var_gnss`, and `var_lidar`. Optional fields are `time_unit` (`s` or `ms`) and the pair `C_li`, `t_i_li`. Note that the time_unit affects the system's resolution and speed. However, it should be compatible with GNSS and LiDAR update frequency.

The output `es_ekf_estimates.npz` (or suitable format) contains the timestamp array and histories of position (`p_est`), velocity (`v_est`), quaternion (`q_est`), and covariance (`p_cov`).

You can also import `run_filter` directly from `es_ekf.py` and supply compatible NumPy arrays without using `.npz`. IMU measurements must be expressed in the body frame; position observations must be aligned to the navigation frame. As mentioned, sensor measurements must have compatible timestamps and units.

## Background

This personal implementation was developed while studying state estimation and localization in the University of Toronto's *Self-Driving Cars* specialization. It is intended to demonstrate the mathematical formulation and software implementation of a 3D ES-EKF using independently supplied sensor data. No Coursera assessment datasets or starter files are distributed here.
