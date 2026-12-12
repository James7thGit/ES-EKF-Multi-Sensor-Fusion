"""Independent 3D Error-State EKF for IMU, GNSS and position-based LiDAR fusion.

Nominal state vector (9x1): position (p, 3x1), velocity (v, 2x1) and quaternion orientation (q, 4x1 Hamiltonian convention; scalar first).
Error state vector (9x1): linearization takes place in navigation-frame orientation perturbation.
IMU quaternion increments: right-side multiplcation; error corrections: left-side multiplication.

This implementation accepts externally-supplied measurements and sensor covariances, and uses functions defined in rotation_math.py file.

NOTE: Memory-efficent version using np.asarray() instead of np.array() syntax for improved latency & added saftey, further enhanced with enforcing
shape and data-type - ensuring dimension compliance across matrix calculations
"""

import numpy as np

from rotation_math import quaternion_to_matrix


def transform_lidar_positions(lidar_positions, C_li, t_i_li):
    # Apply alignment to the LiDAR position observations.
    # NOTE: np.asarray instead of np.array - using the streamed array
    lidar_positions = np.asarray(lidar_positions, dtype=float)
    C_li = np.asarray(C_li, dtype=float).reshape(3, 3)
    t_i_li = np.asarray(t_i_li, dtype=float).reshape(3)

    # Same transformation principle: align LiDAR positions to the common frame.
    Lidar_transformation = (C_li @ lidar_positions.T).T + t_i_li

    return Lidar_transformation


def measurement_update(sensor_var, p_cov_check, y_k, p_check, v_check, q_check):
    # 3.1 Compute Kalman Gain
    # Measurement covariance (3x3)
    R = sensor_var * np.eye(3)

    h_jac = np.zeros((3, 9))
    h_jac[:, 0:3] = np.eye(3)   # Position measurement Jacobian

    K_k = p_cov_check @ h_jac.T @ np.linalg.inv(h_jac @ p_cov_check @ h_jac.T + R)

    # 3.2 Compute estimated error state correction
    # delta_x_k is [delta position, delta velocity, delta orientation], also given by:
    delta_x_k = K_k @ (y_k - p_check)

    # 3.3 Correct predicted state with error state
    p_hat = p_check + delta_x_k[0:3]
    v_hat = v_check + delta_x_k[3:6]
    delta_theta = delta_x_k[6:9]

    # Small-angle quaternion error, resolved in the NAV frame
    q_delta_theta = np.array([1.0,
                    0.5 * delta_theta[0],
                    0.5 * delta_theta[1],
                    0.5 * delta_theta[2]
                ])
    qw, qx, qy, qz = q_delta_theta

    # Left-multiplication error correction: q_hat = q_error ⊗ q_check
    # Keeping the manually constructed quaternion multiplication matrix.
    ohm_q_error = np.array([
        [qw, -qx, -qy, -qz],
        [qx,  qw, -qz,  qy],
        [qy,  qz,  qw, -qx],
        [qz, -qy,  qx,  qw]
    ])
    q_hat = ohm_q_error @ q_check

    # Normalize corrected orientation (unit quaternion constraint; Q-magnitude = 1.0)
    q_hat = q_hat / np.linalg.norm(q_hat)

    # 3.4 Compute corrected covariance
    # Simplified covariance update, as in the original methodology.
    I_mat = np.eye(9)
    p_cov_hat = (I_mat - K_k @ h_jac) @ p_cov_check

    return p_hat, v_hat, q_hat, p_cov_hat

# Function to run the ES-EKF algorithm
###======== NOTE: this function was optimized and organized with AI assistance =========###
def run_filter(imu_t, imu_f, imu_w, gnss_t, gnss_positions, lidar_t, lidar_positions,
               p_init, v_init, q_init, initial_covariance,
               var_imu_f, var_imu_w, var_gnss, var_lidar,
               time_unit = "s", gravity = (0.0, 0.0, -9.81),
               C_li=None, t_i_li=None):
    """Running the 3D ES-EKF using externally supplied time-stamped sensor (IMU - LiDAR & GNSS) data.

    IMU measurements: specific force and angular velocity.
    GNSS / LiDAR observations: time-stamped position vectors.
    LiDAR positions are in a common navigation coordinate frame. Alternatively, an alignment C_li and t_i_li must be provided together.
    """

    # 1. Prepare input arrays and initialize the estimates
    scale = {"s": 1.0, "ms": 0.001}.get(time_unit)
    if scale is None:
        raise ValueError("time_unit must be 's' or 'ms'")

    imu_t = np.asarray(imu_t, dtype=float).reshape(-1) * scale   # reshape(-1) => automatic detection 
    gnss_t = np.asarray(gnss_t, dtype=float).reshape(-1) * scale
    lidar_t = np.asarray(lidar_t, dtype=float).reshape(-1) * scale
    imu_f = np.asarray(imu_f, dtype=float)
    imu_w = np.asarray(imu_w, dtype=float)
    gnss_positions = np.asarray(gnss_positions, dtype=float).reshape(-1, 3)
    lidar_positions = np.asarray(lidar_positions, dtype=float).reshape(-1, 3)

    n = len(imu_t)
    if n < 2 or imu_f.shape != (n, 3) or imu_w.shape != (n, 3):
        raise ValueError("IMU timestamps, force and angular rate must align (N, 3).")
    if len(gnss_t) != len(gnss_positions) or len(lidar_t) != len(lidar_positions):
        raise ValueError("Each position measurement needs a timestamp.")
    if np.any(np.diff(imu_t) <= 0) or np.any(np.diff(gnss_t) < 0) or np.any(np.diff(lidar_t) < 0):
        raise ValueError("Sensor timestamps must be in chronological order.")

    if (C_li is None) != (t_i_li is None):
        raise ValueError("Supply both C_li and t_i_li, or neither.")
    if C_li is not None:
        lidar_positions = transform_lidar_positions(lidar_positions, C_li, t_i_li)

    for var in (var_imu_f, var_imu_w, var_gnss, var_lidar):
        if var <= 0:
            raise ValueError("Sensor variances must be positive.")

    # Alternatively, simply enforce a 3x.., 4x.., or 9x..
    p_est = np.zeros((n, 3))
    v_est = np.zeros((n, 3))
    q_est = np.zeros((n, 4))
    p_cov = np.zeros((n, 9, 9))

    p_est[0] = np.asarray(p_init, dtype=float).reshape(3)
    v_est[0] = np.asarray(v_init, dtype=float).reshape(3)
    q_est[0] = np.asarray(q_init, dtype=float).reshape(4)
    q_est[0] = q_est[0] / np.linalg.norm(q_est[0])
    p_cov[0] = np.asarray(initial_covariance, dtype=float).reshape(9, 9)

    # Initial/next measurement for each position sensor
    gnss_i = 0
    lidar_i = 0
    g = np.asarray(gravity, dtype=float).reshape(3)
    I3 = np.eye(3)

    # The actual nosie covariance affecting the accelerometer and gyro measurments N (Guassian)
    Q_n = np.diag([var_imu_f] * 3 + [var_imu_w] * 3)

    # 2. Main Filter Loop
       
    for k in range(1, n):
        delta_t = imu_t[k] - imu_t[k-1]

        # Motion model inputs: specific force and angular velocity in body frame
        f = np.asarray(imu_f[k-1]).reshape(3)
        w = np.asarray(imu_w[k-1]).reshape(3)

        # 2.1 Update nominal state with IMU inputs
        ## First, C_ns (3x3 DCM rotation matrix) describing the body's orientation frame in NAV frame
        ## Intuition: Rotating the accelerometer vector (acceleration term within the motion model)
        ## Hence: C_ns = R(q)
        ## NOTE: the Quaternion fucntion (imported from rotation_math.py) creates a quaternion object from the four components.
        ## NOTE: the quaternion_to_matrix() convers it into a 3x3 rotation DCM matrix.
        C_ns = quaternion_to_matrix(q_est[k-1])
        a_nav = C_ns @ f + g

        p_check = (p_est[k-1] + delta_t * v_est[k-1] + 0.5 * delta_t**2 * a_nav)
        v_check = v_est[k-1] + delta_t * a_nav

        # Quaternion update: small-angle IMU increment in the body frame
        # Starts with converting angular rates (w) into quaternion (q); incremental IMU rotation
        qw = 1.0
        qx = 0.5 * w[0] * delta_t
        qy = 0.5 * w[1] * delta_t
        qz = 0.5 * w[2] * delta_t

        # Right multiplication: q_k = q_previous ⊗ delta_q - resolved in body/sensor frame
        ## Appromixating qw = 1
        ## ohm_q is delta_q shaped in a 4x4 ohm matrix
        ohm_q = np.array([
            [qw, -qx, -qy, -qz],
            [qx,  qw,  qz, -qy],
            [qy, -qz,  qw,  qx],
            [qz,  qy, -qx,  qw]
        ])
        q_k = ohm_q @ q_est[k-1]

        ## Normalize the resulting quaternion to avoid rounding error stacking over time (ensures validity of Quatornion constraint)
        q_check = q_k / np.linalg.norm(q_k)

        # 2.2 Linearize the motion model

        ## Jacobian calculations are done externally to calculate the partial derivative of motion model w.r.t states vector
        
            ## A) define Error state (position 3x1, velocity 3x1, and orientation 3x1 [represented in Nav or Global frame])
            ## Error state = true state - nominal state

        # Navigation-frame orientation error (global error-state convention) - Acceleration alignment (specific force in NAV)
        a = C_ns @ f

        # Manually constructed skew-symmetric matrix of aligned specific force
        a_skew_sym = np.array([
            [0,     -a[2],  a[1]],
            [a[2],   0,    -a[0]],
            [-a[1],  a[0],  0]
        ])

        # State transition Jacobian F_j (9x9). [6:9, 6:9] is I3 for NAV-frame error
        F_j = np.eye(9)
        F_j[0:3, 3:6] = delta_t * I3
        F_j[0:3, 6:9] = -0.5 * delta_t**2 * a_skew_sym
        F_j[3:6, 6:9] = -delta_t * a_skew_sym
        # F_j[6:9, 6:9] remains I3 for NAV-frame orientation error
        
        # Process-noise jacobian L_j 9x6. [NOTE: Jac is 1x3 for the rest]
        # P.D of position model w.r.t accelormeter noise - position noise sensitivity
        p_to_nf = -0.5 * delta_t**2 * C_ns @ I3

        # P.D of velocity model w.r.t IMU f noise - velocity noise sensitivity
        v_to_nf = -delta_t * C_ns @ I3

        # P.D of orientation (quaternion) w.r.t Gyro noise (NAV- frame error) - orientation noise sensitivity
        q_to_nw = -delta_t * C_ns @ I3

        # Construct the final L Jacobian [9 inputs (p, v, theta) x 6 outputs (f & w)]
        L_j = np.zeros((9, 6))
        L_j[0:3, 0:3] = p_to_nf
        L_j[3:6, 0:3] = v_to_nf
        L_j[6:9, 3:6] = q_to_nw

        # 2.3 Propagate uncertainty
        p_cov_check = (F_j @ p_cov[k-1] @ F_j.T
                       + L_j @ Q_n @ L_j.T)

        # 2.4 Check availability of GNSS and LiDAR measurements
        # Process measurements in timestamp order, applying available corrections at the end of this IMU interval (discrete approximation).
        ### ===== NOTE: this section was optimized with AI assistance ===== ###
        while True:
            gnss_time = gnss_t[gnss_i] if gnss_i < len(gnss_t) else np.inf
            lidar_time = lidar_t[lidar_i] if lidar_i < len(lidar_t) else np.inf

            if min(gnss_time, lidar_time) > imu_t[k]:
                break

            if gnss_time <= lidar_time:
                if gnss_time > imu_t[k-1]:
                    y_k = gnss_positions[gnss_i]
                    p_check, v_check, q_check, p_cov_check = measurement_update(
                        var_gnss, p_cov_check, y_k, p_check, v_check, q_check
                    )
                gnss_i += 1
            else:
                if lidar_time > imu_t[k-1]:
                    y_k = lidar_positions[lidar_i]
                    p_check, v_check, q_check, p_cov_check = measurement_update(
                        var_lidar, p_cov_check, y_k, p_check, v_check, q_check
                    )
                lidar_i += 1

        # 2.5 Save corrected estimates and covariance
        p_est[k] = p_check
        v_est[k] = v_check
        q_est[k] = q_check
        p_cov[k] = p_cov_check

    return p_est, v_est, q_est, p_cov
