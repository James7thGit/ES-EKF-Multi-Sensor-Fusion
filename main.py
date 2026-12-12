"""The main file connects independent sensor readings (arrays) to the ES-EKF and save its state history/evolution.

It is possible to run this via terminal using: python main.py measurments_path.npz (or suitable format. npz provides compressed numpy arrays)

"""
### ==== NOTE: this code was optimized with the assistance of AI ====
import sys
import numpy as np

from es_ekf import run_filter


def main(input_path):
    # Load supplied sensor measurements
    
    with np.load(input_path, allow_pickle=False) as data:

        # Optional LiDAR calibration parameters, if provided
        # creating an empty dictionary
        options = {}

        if "C_li" in data.files and "t_i_li" in data.files:
            options["C_li"] = data["C_li"]
            options["t_i_li"] = data["t_i_li"]

        # Check time units (default = seconds)
        time_unit = "s"

        if "time_unit" in data.files:
            time_unit = str(data["time_unit"].item())


        # Run the filter while also storing position, velocity, quaternion and covariance
        p_est, v_est, q_est, p_cov = run_filter(
            imu_t=data["imu_t"],
            imu_f=data["imu_f"],
            imu_w=data["imu_w"],
            gnss_t=data["gnss_t"],
            gnss_positions=data["gnss_positions"],
            lidar_t=data["lidar_t"],
            lidar_positions=data["lidar_positions"],
            p_init=data["p_init"],
            v_init=data["v_init"],
            q_init=data["q_init"],
            initial_covariance=data["P_init"],
            var_imu_f=float(data["var_imu_f"]),
            var_imu_w=float(data["var_imu_w"]),
            var_gnss=float(data["var_gnss"]),
            var_lidar=float(data["var_lidar"]),
            time_unit=time_unit,
            **options
        )

        np.savez("es_ekf_estimates.npz", imu_t=data["imu_t"],
                 p_est=p_est, v_est=v_est, q_est=q_est, p_cov=p_cov)

    print("Saved state history in es_ekf_estimates.npz")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python main.py path/to/measurements.npz")
    main(sys.argv[1])
