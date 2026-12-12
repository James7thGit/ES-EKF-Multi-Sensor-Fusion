""" Minimal quaternion rotation function for the independent ES-EKF.

- Quaternion convention: Hamiltonian (scalar first) [w, x, y, z].
- C_ns maps vectors from the sensor/body frame into the navigation frame.

"""
import numpy as np

def quaternion_to_matrix(q):
    ## Convert a Hamiltonian quaternion to a 3x3 rotation matrix equiv - Ensuring np.asarray, enforcing data type, and applying normalization
    q = np.asarray(q, dtype=float).reshape(4)
    q = q / np.linalg.norm(q)
    qw, qx, qy, qz = q

    # DCM (Direct Cosine Matrix) from the four quaternion components.
    C_ns = np.array([
        [1 - 2 * (qy**2 + qz**2), 2 * (qx*qy - qw*qz),     2 * (qx*qz + qw*qy)],
        [2 * (qx*qy + qw*qz),     1 - 2 * (qx**2 + qz**2), 2 * (qy*qz - qw*qx)],
        [2 * (qx*qz - qw*qy),     2 * (qy*qz + qw*qx),     1 - 2 * (qx**2 + qy**2)]
    ], dtype=float)

    return C_ns
