"""Habitat coordinates and NavGPT waypoint transforms. Angles are in radians."""

import math

NORM = (1.0, 0.433, math.pi / 6 * 4)
STOP_MAG, STOP_THETA = 0.25, math.pi / 6  # vla_client.suggests_arrival


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qrot(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    dx, dy, dz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * w * cx + 2 * dx, vy + 2 * w * cy + 2 * dy, vz + 2 * w * cz + 2 * dz)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def yaw_of(q_wxyz) -> float:
    """Heading (CCW about +Y) of the agent's forward (-Z) axis; 0 = looking along world -Z."""
    fx, _, fz = qrot(q_wxyz, (0.0, 0.0, -1.0))
    return math.atan2(-fx, -fz)


def to_agent(p0, q0, pts):
    """World points -> agent-frame (x forward, y left) at pose (p0, q0)."""
    inv = qconj(q0)
    out = []
    for p in pts:
        d = qrot(inv, (p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]))
        out.append((-d[2], -d[0]))
    return out


def compose_relative(position, rotation_wxyz, rel_x, rel_y, rel_theta):
    """= vla_client.compose_relative (returns position, rotation XYZW)."""
    q = tuple(float(v) for v in rotation_wxyz)
    local = (-float(rel_y), 0.0, -float(rel_x))
    rx, ry, rz = qrot(q, local)
    p_new = [float(position[0]) + rx, float(position[1]) + ry, float(position[2]) + rz]
    half = float(rel_theta) / 2.0
    qn = qmul(q, (math.cos(half), 0.0, math.sin(half), 0.0))
    return p_new, [qn[1], qn[2], qn[3], qn[0]]


def suggests_arrival(navigation) -> bool:
    last = navigation[-1]
    return (
        math.hypot(float(last[0]), float(last[1])) < STOP_MAG and abs(float(last[2])) < STOP_THETA
    )


def normalise(metric):
    return [[w[0] / NORM[0], w[1] / NORM[1], w[2] / NORM[2]] for w in metric]


def dist(a, b) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def dist_xz(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[2]) - float(b[2]))
