"""Rotations in plain numpy (quaternions x, y, z, w as robosuite reports them).

Kept free of scipy on purpose: the LeRobot environment on the pod takes numpy 1.26 from the system while its own
scipy needs numpy 2, so importing scipy.spatial there fails. Also holds the geodesic distance and the chordal L2
mean used by the Yan and Shen state operator.
"""
import numpy as np


class Rotation:
    def __init__(self, matrix):
        self._m = np.asarray(matrix, dtype=np.float64)

    @classmethod
    def from_quat(cls, q):
        x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
        return cls(np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]))

    @classmethod
    def from_matrix(cls, m):
        return cls(m)

    @classmethod
    def from_rotvec(cls, v):
        v = np.asarray(v, dtype=np.float64)
        angle = np.linalg.norm(v)
        if angle < 1e-12:
            return cls(np.eye(3))
        x, y, z = v / angle * np.sin(angle / 2.0)
        return cls.from_quat([x, y, z, np.cos(angle / 2.0)])

    def inv(self):
        return Rotation(self._m.T)

    def __mul__(self, other):
        return Rotation(self._m @ other._m)

    def as_matrix(self):
        return self._m.copy()

    def as_quat(self):
        m = self._m
        t = np.trace(m)
        if t > 0:
            s = 2.0 * np.sqrt(t + 1.0)
            q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        else:
            i = int(np.argmax(np.diag(m)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
            q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
            q[i] = 0.25 * s
            q[j] = (m[j, i] + m[i, j]) / s
            q[k] = (m[k, i] + m[i, k]) / s
        q = np.array(q)
        return q if q[3] >= 0 else -q

    def as_rotvec(self):
        x, y, z, w = self.as_quat()
        v = np.array([x, y, z])
        n = np.linalg.norm(v)
        if n < 1e-12:
            return 2.0 * v
        return v / n * 2.0 * np.arctan2(n, w)


def geodesic(a, b):
    """Angle in radians of the rotation that takes a to b (geodesic distance on SO(3))."""
    c = (np.trace(a.as_matrix().T @ b.as_matrix()) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def chordal_mean(rotations):
    """argmin over R in SO(3) of sum_i ||R_i - R||_F^2: the projection of the mean matrix onto SO(3)."""
    m = np.mean([r.as_matrix() for r in rotations], axis=0)
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    return Rotation(u @ np.diag([1.0, 1.0, d]) @ vt)


def signed_like(q, ref):
    """q or -q, whichever has a non-negative dot product with ref.

    Both represent the same rotation, but the axis-angle state the policies receive (OFT quat2axisangle,
    LeRobot's LIBERO processor) depends on the sign; the simulator does not normalize it and the LIBERO
    end effector points down (angle near pi, w near 0), so a transformed quaternion keeps the raw sign."""
    q = np.asarray(q, dtype=np.float64)
    return q if float(np.dot(q, np.asarray(ref, dtype=np.float64))) >= 0 else -q
