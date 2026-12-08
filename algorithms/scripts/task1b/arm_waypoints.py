#!/usr/bin/env python3

'''
*****************************************************************************************
*
*                   ===============================================
*                         StrataCobot (SC) Theme (eYRC 2026-27)
*                   ===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          1877
# Author List:      Siri Mahantesh Kittur Math
# Filename:         arm_waypoints.py

# APPROACH
# --------
# Pick-and-place style motion, gripper ALWAYS pointing straight down (wrist pitch).
#
#   0. TILT   : at the start pose the tool is rotated from horizontal to vertical by
#               moving wrist_1 (together with lift/elbow so the TCP stays put).
#   1. For every waypoint:
#        a) RISE    : straight UP (only z changes) to a high travel height
#        b) TRAVEL  : move in x/y only, at that high height, to above the next waypoint
#        c) DESCEND : straight DOWN (only z changes) onto the waypoint, hold 2 s
#
# Tool-down means  lift + elbow + wrist_1 = S_DOWN  (wrist_2 = wrist_3 = pi/2 fixed),
# so the arm is a 3-DOF problem (pan, lift, elbow) solved by a small numeric IK that
# follows every straight TCP line in 1 cm steps, always seeded from the previous
# solution (no elbow flips).
#
# The travel height is an ABSOLUTE height (TRAVEL_Z). If a waypoint is too far away
# to reach that high with the tool pointing down (e.g. WP2, ~0.8 m from the base),
# the hover height is lowered step by step until it is reachable; only as a last
# resort is the hover point moved slightly toward the base.
#
# Motion uses delta_joint_controller; joint speed norm capped at 0.30 rad/s
# (rulebook cap 0.35), TCP speed planned at 0.10 m/s (cap 0.15).


################### IMPORT MODULES #######################

import rclpy
import math
import time

from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, String


##################### TASK CONSTANTS #######################

waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2
    (-0.7430,  0.5280, 0.1967),   # 3
    (-0.4097,  0.5280, 0.1967),   # 4
    (-0.0763,  0.5280, 0.1967),   # 5
]

servo_ns         = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'
base_frame       = 'base_link'

joint_names = [
    'shoulder_pan_joint',    # 0
    'shoulder_lift_joint',   # 1
    'elbow_joint',           # 2
    'wrist_1_joint',         # 3
    'wrist_2_joint',         # 4
    'wrist_3_joint',         # 5
]

# arm_status codes (inferred from the servo binary + your logs)
ARM_STATUS_SINGULARITY     = 21   # CRITICAL_SINGULARITY (latched)
ARM_STATUS_OVERLOAD_WARN   = 14   # most likely WARNING_OVERLOAD (joint torque)
ARM_STATUS_COLLISION       = 22   # CRITICAL_COLLISION (latched until unlocked)

# ---- UR kinematics (FK matches logged joints/TCP to < 1 mm) ----
UR_D     = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
UR_A     = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
UR_ALPHA = [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]
TOOL_OFFSET = 0.0205

# ---- Posture ----
WRIST_2 = math.pi / 2
WRIST_3 = math.pi / 2
# With wrist_2 = wrist_3 = pi/2 the tool Z axis points straight DOWN when
# lift + elbow + wrist_1 = pi/2 (mod 2*pi). The branch nearest to the start pose is
# picked in build_legs().
S_DOWN = -3.0 * math.pi / 2.0

# ---- Pick-and-place heights (ABSOLUTE z in base_link) ----
TRAVEL_Z      = 0.55          # m  preferred height for all x/y travel (arm "fully up")
HOVER_MIN     = 0.06          # m  lowest hover allowed above a waypoint (near reach limit)
HOVER_STEP    = 0.02          # m  hover height is lowered in these steps if IK fails
TILT_STEP     = 0.05          # rad  step of the tool-pitch rotation at the start
MAX_Q_JUMP    = 0.30          # rad  larger jump between 1 cm steps = branch flip -> reject

# ---- Motion limits ----
TCP_SPEED_TARGET  = 0.10      # m/s   waypoint legs
TCP_SPEED_GUARD   = 0.135     # m/s   measured above this -> slow down
JOINT_NORM_MAX    = 0.30      # rad/s  (rulebook cap is 0.35, never exceed it)
JOINT_SPEED_MIN   = 0.03      # rad/s
KP_JOINT          = 1.5
PATH_STEP_CART    = 0.01      # m     spacing of Cartesian legs
LOOKAHEAD         = 4         # path points to aim ahead
SEARCH_WINDOW     = 40

# ---- Arrival / hold ----
JOINT_TOL     = 0.004
LEG_END_TOL   = 0.03          # non-hold legs: switch to next leg when this close
POSITION_TOL  = 0.008
DRIFT_TOL     = 0.015
HOLD_SECONDS  = 2.0

# ---- Fault handling ----
FROZEN_TICKS  = 40
MAX_TRIMS     = 5


##################### KINEMATICS / PLANNING HELPERS #######################

def _matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def fk_full(q):
    T = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(UR_ALPHA[i]), math.sin(UR_ALPHA[i])
        A = [[ct, -st * ca,  st * sa, UR_A[i] * ct],
             [st,  ct * ca, -ct * sa, UR_A[i] * st],
             [0.0,      sa,       ca, UR_D[i]],
             [0.0,     0.0,      0.0, 1.0]]
        T = _matmul(T, A)
    return T


def fk_pos(q):
    """TCP position (x, y, z) in base_link."""
    T = fk_full(q)
    return (T[0][3] + TOOL_OFFSET * T[0][2],
            T[1][3] + TOOL_OFFSET * T[1][2],
            T[2][3] + TOOL_OFFSET * T[2][2])


def tool_z_axis(q):
    """Direction the gripper points (unit vector, base_link). Down = (0, 0, -1)."""
    T = fk_full(q)
    return (T[0][2], T[1][2], T[2][2])


def arm_q(pan, lift, elbow, S):
    """Full joint vector with constant tool pitch (wrist_1 = S - lift - elbow)."""
    return [pan, lift, elbow, S - lift - elbow, WRIST_2, WRIST_3]


def _solve3(J, b):
    M = [J[0][:] + [b[0]], J[1][:] + [b[1]], J[2][:] + [b[2]]]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, 4):
                    M[r][k] -= f * M[c][k]
    return [M[i][3] / M[i][i] for i in range(3)]


def solve_ik(target, seed, S):
    """Newton IK for (pan, lift, elbow) -> TCP == target at tool pitch S. Returns (x, ok)."""
    x = list(seed)
    for _ in range(200):
        p = fk_pos(arm_q(x[0], x[1], x[2], S))
        e = [p[i] - target[i] for i in range(3)]
        if math.sqrt(sum(v * v for v in e)) < 1e-7:
            return x, True
        J = [[0.0] * 3 for _ in range(3)]
        for k in range(3):
            xs = list(x)
            xs[k] += 1e-6
            ps = fk_pos(arm_q(xs[0], xs[1], xs[2], S))
            for r in range(3):
                J[r][k] = (ps[r] - p[r]) / 1e-6
        step = _solve3(J, [-v for v in e])
        if step is None:
            return x, False
        n = math.sqrt(sum(v * v for v in step))
        if n > 0.2:
            step = [v * 0.2 / n for v in step]
        x = [x[i] + step[i] for i in range(3)]
    return x, False


def jdist(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(len(a))))


def cartesian_line(pa, pb, x_seed, S, step=PATH_STEP_CART):
    """
    Straight TCP line pa -> pb solved with IK at tool pitch S.
    Returns (path, x_end, ok). ok is False if IK fails or the solution jumps branch.
    """
    L = math.dist(pa, pb)
    n = max(1, int(math.ceil(L / step)))
    x, path, all_ok = list(x_seed), [], True
    prev_q = arm_q(x[0], x[1], x[2], S)
    for i in range(1, n + 1):
        t = [pa[k] + (pb[k] - pa[k]) * i / n for k in range(3)]
        x, ok = solve_ik(t, x, S)
        q = arm_q(x[0], x[1], x[2], S)
        if jdist(q, prev_q) > MAX_Q_JUMP:
            ok = False
        all_ok = all_ok and ok
        path.append(q)
        prev_q = q
    return path, x, all_ok


def tilt_to_down(q_start, S0, S1, step=TILT_STEP):
    """Rotate tool pitch S0 -> S1 (wrist_1 pitch) while the TCP stays at its start position."""
    p0 = fk_pos(q_start)
    x = [q_start[0], q_start[1], q_start[2]]
    n = max(1, int(math.ceil(abs(S1 - S0) / step)))
    path, all_ok = [], True
    for j in range(1, n + 1):
        S = S0 + (S1 - S0) * j / n
        x, ok = solve_ik(p0, x, S)
        all_ok = all_ok and ok
        path.append(arm_q(x[0], x[1], x[2], S))
    return path, x, all_ok


def _hover_point(wp, hover_z, inset):
    """Hover point above wp at absolute height hover_z; inset > 0 also moves it toward the base."""
    r = math.hypot(wp[0], wp[1])
    k = 0.0 if r < 1e-6 else inset / r
    return (wp[0] * (1.0 - k), wp[1] * (1.0 - k), hover_z)


def _plan_waypoint(prev_pos, x, wp, hover_z, inset, rise_to, S):
    """
    Plan rise (optional) -> travel -> descend for one waypoint.
    rise_to = hover point of the waypoint we are leaving, or None.
    Returns (segments, x_end, ok, hover_pos).
    """
    segs, ok_all = [], True
    cur = prev_pos
    if rise_to is not None:
        path, x, ok = cartesian_line(cur, rise_to, x, S)
        ok_all = ok_all and ok
        segs.append(('rise', path, False))
        cur = rise_to
    hover = _hover_point(wp, hover_z, inset)
    path, x, ok = cartesian_line(cur, hover, x, S)
    ok_all = ok_all and ok
    segs.append(('travel', path, False))
    path, x, ok = cartesian_line(hover, wp, x, S)
    ok_all = ok_all and ok
    segs.append(('descend', path, True))
    return segs, x, ok_all, hover


def _hover_candidates(wp):
    """
    Preferred: straight above the waypoint at TRAVEL_Z (arm fully up), then lower and
    lower. Fallback near the reach limit: a bit toward the base.
    Returns list of (hover_z, inset).
    """
    c = []
    z = TRAVEL_Z
    while z >= wp[2] + HOVER_MIN - 1e-9:
        c.append((z, 0.0))
        z -= HOVER_STEP
    for inset in (0.04, 0.08, 0.12, 0.16):
        c.append((min(TRAVEL_Z, wp[2] + 0.12), inset))
    return c


def build_legs(q_start):
    """
    leg = {'name', 'path': [q,...], 'hold': bool, 'wp': index (hold legs), 'speed': m/s}
    Order: tilt, then per waypoint [rise], travel, descend(+hold).
    Returns (legs, all_ok, info_strings).
    """
    global S_DOWN
    S0 = q_start[1] + q_start[2] + q_start[3]
    # nearest branch of "tool pointing down": S = pi/2 + 2*pi*k
    S_DOWN = math.pi / 2 + 2 * math.pi * round((S0 - math.pi / 2) / (2 * math.pi))

    legs, all_ok, info = [], True, []

    # ---- 0. tilt the gripper from horizontal to vertical (wrist pitch), TCP fixed ----
    path, x, ok = tilt_to_down(q_start, S0, S_DOWN)
    all_ok = all_ok and ok
    legs.append({'name': 'tilt gripper down', 'path': path, 'hold': False,
                 'wp': None, 'speed': TCP_SPEED_TARGET})
    cur = fk_pos(q_start)
    rise_to = None              # no rise needed before the first waypoint

    # ---- 1. waypoints ----
    for i, wp in enumerate(waypoints):
        chosen = None
        cands = _hover_candidates(wp)
        for hz, inset in cands:
            segs, x_end, ok, hover = _plan_waypoint(cur, x, wp, hz, inset, rise_to, S_DOWN)
            if ok:
                chosen = (segs, x_end, hover, hz, inset)
                break
        if chosen is None:
            hz, inset = cands[-1]
            segs, x_end, ok, hover = _plan_waypoint(cur, x, wp, hz, inset, rise_to, S_DOWN)
            chosen = (segs, x_end, hover, hz, inset)
            all_ok = False
        segs, x, hover, hz, inset = chosen
        info.append(f'WP{i+1}: hover z={hz:.2f} m ({(hz-wp[2])*100:.0f} cm above)'
                    + (f', {inset*100:.0f} cm toward base (near reach limit)' if inset > 0 else ''))
        for kind, path, hold in segs:
            if kind == 'rise':
                name = f'WP{i}: rise'
            elif kind == 'travel':
                name = f'to above WP{i+1}' if i == 0 else f'WP{i}->above WP{i+1}'
            else:
                name = f'descend to WP{i+1}'
            legs.append({'name': name, 'path': path, 'hold': hold,
                         'wp': i if hold else None, 'speed': TCP_SPEED_TARGET})
        cur = wp
        rise_to = hover

    return legs, all_ok, info


def tcp_gain(q, direction, eps=0.02):
    """TCP metres moved per rad of joint motion along `direction`."""
    p0 = fk_pos(q)
    p1 = fk_pos([q[k] + direction[k] * eps for k in range(6)])
    return math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3))) / eps


def path_follow(q, path, idx, hold_leg, tcp_speed, speed_scale=1.0):
    """
    One control step of the path follower.
    Returns (vel[6], idx, d_end, speed, gain).
    The joint-velocity NORM is always <= JOINT_NORM_MAX and the predicted TCP
    speed <= tcp_speed * speed_scale.
    """
    last = len(path) - 1
    hi = min(idx + SEARCH_WINDOW, last)
    best, bd = idx, 1e9
    for k in range(idx, hi + 1):
        d = jdist(q, path[k])
        if d < bd:
            best, bd = k, d
    idx = best
    tgt = path[min(idx + LOOKAHEAD, last)]
    d_end = jdist(q, path[last])

    err = [tgt[k] - q[k] for k in range(6)]
    en = math.sqrt(sum(v * v for v in err))
    if en < 1e-9 or d_end < 1e-9:
        return [0.0] * 6, idx, d_end, 0.0, 0.0
    direction = [v / en for v in err]

    gain = tcp_gain(q, direction)
    s_max = min(JOINT_NORM_MAX, tcp_speed * speed_scale / max(gain, 1e-3))
    s = min(KP_JOINT * d_end, s_max) if hold_leg else s_max
    s = max(s, min(JOINT_SPEED_MIN, s_max))
    return [d * s for d in direction], idx, d_end, s, gain


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):

    def __init__(self):

        super().__init__(
            'arm_waypoints_node',
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    'use_sim_time',
                    rclpy.Parameter.Type.BOOL,
                    True,
                )
            ]
        )

        ############ PUBLISHERS ############
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        ############ SUBSCRIPTIONS ############
        self.tcp_sub = self.create_subscription(
            PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(
            Int32, '/arm_status', self.armstatuscb, 10)
        self.detail_sub = self.create_subscription(
            String, '/arm_status_detail', self.armdetailcb, 10)
        self.last_detail = ''

        ############ SERVICE CLIENTS ############
        self.switch_cli = self.create_client(
            SwitchController, f'{servo_ns}/switch_controller')
        self.unlock_cli = self.create_client(
            Trigger, f'{servo_ns}/unlock_protective_stop')

        ############ FEEDBACK ############
        self.tcp_pos      = None
        self.joint_angles = None
        self.arm_status   = None

        ############ LEG TRACKING ############
        self.legs             = []
        self.leg_i            = 0
        self.path_idx         = 0
        self.holding          = False
        self.hold_start_time  = None
        self.trim_count       = 0

        ############ FAULT / SPEED MONITORING ############
        self.tick             = 0
        self.prev_d_end       = None
        self.stuck_ticks      = 0
        self.unlock_pending   = False
        self.last_unlock_time = -10.0
        self.speed_scale      = 1.0
        self.win_t            = None
        self.win_pos          = None
        self.last_tcp_speed   = 0.0

        ############ STARTUP SEQUENCE ############
        self.get_logger().info('--- STARTUP: waiting for TCP pose, joint states, arm status ---')
        self._wait_for_first_data()

        self._plan()

        self.get_logger().info('--- STARTUP: unlocking any latched safety state ---')
        self._blocking_unlock()

        self.get_logger().info('--- STARTUP: making sure delta_joint_controller is active ---')
        self._blocking_switch_to_joint()

        self.timer = self.create_timer(0.05, self.process_waypoints)
        self.get_logger().info('=== Node ready. ===')


    # ==================================================================
    # CALLBACKS
    # ==================================================================

    def tcpposecb(self, data):
        p = data.pose.position
        self.tcp_pos = (p.x, p.y, p.z)

    def jointstatecb(self, data):
        try:
            self.joint_angles = [
                data.position[data.name.index(j)] for j in joint_names
            ]
        except (ValueError, IndexError):
            self.joint_angles = None

    def armstatuscb(self, data):
        if self.arm_status != data.data:
            self.get_logger().info(f'arm_status: {self.arm_status} -> {data.data}')
        self.arm_status = data.data

    def armdetailcb(self, data):
        # The servo explains WHY it is in a non-zero state (which links collide, which
        # joint is near its limit ...). Always log changes so the cause is visible.
        if data.data != self.last_detail:
            self.last_detail = data.data
            if data.data:
                self.get_logger().warn(f'[arm_status_detail] {data.data}')


    # ==================================================================
    # STARTUP HELPERS (before rclpy.spin)
    # ==================================================================

    def _wait_for_first_data(self, timeout=15.0):
        start = time.monotonic()
        while ((self.tcp_pos is None or self.joint_angles is None or self.arm_status is None)
               and time.monotonic() - start < timeout):
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.tcp_pos is None or self.joint_angles is None:
            self.get_logger().error('Did not receive TCP pose / joint states in time!')

    def _plan(self):
        if self.joint_angles is None or self.tcp_pos is None:
            return
        q0 = self.joint_angles
        self.get_logger().info(f'Start joints: {[round(v, 3) for v in q0]}')

        model = fk_pos(q0)
        err = math.sqrt(sum((model[i] - self.tcp_pos[i]) ** 2 for i in range(3)))
        if err > 0.01:
            self.get_logger().error(f'Kinematic model mismatch ({err*1000:.0f} mm)!')
        else:
            self.get_logger().info(f'Kinematic model check OK ({err*1000:.1f} mm).')

        self.legs, ok, info = build_legs(list(q0))
        if not ok:
            self.get_logger().error('IK did not converge somewhere along the path!')
        for line in info:
            self.get_logger().info(line)
        for leg in self.legs:
            end = leg['path'][-1]
            tz = tool_z_axis(end)
            self.get_logger().info(
                f"leg '{leg['name']}': {len(leg['path'])} pts, end joints="
                f"{[round(v, 3) for v in end]}, tool_z_end=({tz[0]:.2f}, {tz[1]:.2f}, {tz[2]:.2f})")

    def _blocking_unlock(self):
        if not self.unlock_cli.wait_for_service(timeout_sec=10.0):
            self.get_logger().warn('unlock_protective_stop not available.')
            return
        future = self.unlock_cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        if future.done():
            try:
                res = future.result()
                self.get_logger().info(f'Unlock: success={res.success}, msg={res.message}')
            except Exception as e:
                self.get_logger().warn(f'Unlock exception: {e}')

    def _blocking_switch_to_joint(self):
        if not self.switch_cli.wait_for_service(timeout_sec=20.0):
            self.get_logger().error('switch_controller service unavailable.')
            return
        req = SwitchController.Request()
        req.activate_controllers   = [joint_controller]
        req.deactivate_controllers = [twist_controller]
        req.strictness             = SwitchController.Request.BEST_EFFORT
        future = self.switch_cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        if not future.done():
            self.get_logger().warn('switch_controller timed out (may already be active).')
            return
        try:
            result = future.result()
            self.get_logger().info(
                f'Switch to joint controller: ok={result.ok if result is not None else None}')
        except Exception as e:
            self.get_logger().warn(f'switch_controller exception: {e}')


    # ==================================================================
    # ASYNC UNLOCK
    # ==================================================================

    def _request_unlock(self, reason):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.unlock_pending or now - self.last_unlock_time < 0.5:
            return
        self.unlock_pending   = True
        self.last_unlock_time = now
        self.get_logger().warn(f'Unlock requested ({reason}).')
        future = self.unlock_cli.call_async(Trigger.Request())
        future.add_done_callback(self._cb_unlock_done)

    def _cb_unlock_done(self, future):
        try:
            res = future.result()
            self.get_logger().info(f'[unlock] {res.success} | {res.message}')
        except Exception as e:
            self.get_logger().warn(f'[unlock] exception: {e}')
        self.unlock_pending = False


    # ==================================================================
    # COMMAND PUBLISHING
    # ==================================================================

    def publish_zero(self):
        self.publish_joint_velocities([0.0] * 6)

    def publish_joint_velocities(self, vel):
        # last line of defence: never exceed the joint-velocity cap
        n = math.sqrt(sum(v * v for v in vel))
        if n > JOINT_NORM_MAX:
            vel = [v * JOINT_NORM_MAX / n for v in vel]
        msg = JointJog()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.joint_names     = list(joint_names)
        msg.velocities      = [float(v) for v in vel]
        msg.duration        = 0.0
        self.joint_pub.publish(msg)


    # ==================================================================
    # SPEED MONITOR
    # ==================================================================

    def _update_speed_monitor(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.win_t is None:
            self.win_t, self.win_pos = now, self.tcp_pos
            return
        dt = now - self.win_t
        if dt < 0.5:
            return
        dpos = math.sqrt(sum((self.tcp_pos[i] - self.win_pos[i]) ** 2 for i in range(3)))
        self.last_tcp_speed = dpos / dt
        if self.last_tcp_speed > TCP_SPEED_GUARD:
            self.speed_scale = max(0.3, self.speed_scale * 0.7)
            self.get_logger().warn(
                f'TCP speed {self.last_tcp_speed:.3f} m/s too high, speed_scale -> {self.speed_scale:.2f}')
        elif self.last_tcp_speed < 0.7 * TCP_SPEED_TARGET and self.speed_scale < 1.0:
            self.speed_scale = min(1.0, self.speed_scale * 1.1)
        self.win_t, self.win_pos = now, self.tcp_pos


    # ==================================================================
    # MAIN CONTROL LOOP: 20 Hz
    # ==================================================================

    def _next_leg(self):
        self.leg_i           += 1
        self.path_idx         = 0
        self.holding          = False
        self.hold_start_time  = None
        self.prev_d_end       = None
        self.stuck_ticks      = 0
        self.trim_count       = 0
        self.win_t            = None
        if self.leg_i < len(self.legs):
            self.get_logger().info(f"=== leg {self.leg_i+1}/{len(self.legs)}: {self.legs[self.leg_i]['name']} ===")

    def process_waypoints(self):

        if self.tcp_pos is None or self.joint_angles is None or self.arm_status is None:
            return
        if not self.legs:
            return
        if self.leg_i >= len(self.legs):
            self.publish_zero()
            return

        self.tick += 1
        leg  = self.legs[self.leg_i]
        q    = self.joint_angles
        now  = self.get_clock().now()

        if self.arm_status == ARM_STATUS_SINGULARITY:
            self.publish_zero()
            self._request_unlock(f"status 21 in leg '{leg['name']}'")
            return

        path = leg['path']
        vel, self.path_idx, d_end, s_cmd, gain = path_follow(
            q, path, self.path_idx, leg['hold'], leg['speed'], self.speed_scale)

        # ---------------- hold phase ----------------
        if self.holding:
            wp = waypoints[leg['wp']]
            tcp_dist = math.dist(wp, self.tcp_pos)
            self.publish_zero()
            if tcp_dist > DRIFT_TOL:
                self.get_logger().warn('Drifted, restarting hold.')
                self.holding = False
                self.hold_start_time = None
                return
            elapsed = (now - self.hold_start_time).nanoseconds / 1e9
            if elapsed >= HOLD_SECONDS:
                self.get_logger().info(f"WP {leg['wp']+1} held for {elapsed:.2f} s!")
                self._next_leg()
            return

        # ---------------- arrival ----------------
        if not leg['hold']:
            if d_end <= LEG_END_TOL:
                self._next_leg()
                return
        else:
            wp = waypoints[leg['wp']]
            tcp_dist = math.dist(wp, self.tcp_pos)
            if d_end <= JOINT_TOL:
                self.publish_zero()
                if tcp_dist <= POSITION_TOL:
                    self.holding = True
                    self.hold_start_time = now
                    self.get_logger().info(
                        f"WP {leg['wp']+1} reached ({tcp_dist:.4f} m). Holding {HOLD_SECONDS:.0f} s...")
                elif self.trim_count < MAX_TRIMS:
                    model = fk_pos(q)
                    corr  = [self.tcp_pos[i] - model[i] for i in range(3)]
                    adj   = [wp[i] - corr[i] for i in range(3)]
                    x, ok = solve_ik(adj, path[-1][:3], S_DOWN)
                    if ok:
                        path[-1] = arm_q(x[0], x[1], x[2], S_DOWN)
                    self.trim_count += 1
                    self.get_logger().warn(
                        f'WP {leg["wp"]+1}: {tcp_dist*1000:.1f} mm off, trim {self.trim_count}/{MAX_TRIMS}.')
                return

        # ---------------- frozen-arm detection ----------------
        if self.prev_d_end is not None and s_cmd > 0.02:
            if self.prev_d_end - d_end < 1e-4:
                self.stuck_ticks += 1
            else:
                self.stuck_ticks = 0
        self.prev_d_end = d_end

        if self.stuck_ticks >= FROZEN_TICKS:
            self.get_logger().warn(
                f"FROZEN in '{leg['name']}', arm_status={self.arm_status}, "
                f"|cmd|={s_cmd:.3f} rad/s, joints={[round(v, 3) for v in q]}")
            self.stuck_ticks = 0
            self.speed_scale = max(0.3, self.speed_scale * 0.6)
            self._request_unlock('arm frozen')

        # ---------------- command ----------------
        self.publish_joint_velocities(vel)
        self._update_speed_monitor()

        if self.tick % 10 == 0:
            self.get_logger().info(
                f"[{leg['name']}] leg_err={d_end:.3f} rad | cmd={s_cmd:.3f} rad/s | "
                f"tcp_v={self.last_tcp_speed:.3f} m/s | pos=[{self.tcp_pos[0]:.3f}, "
                f"{self.tcp_pos[1]:.3f}, {self.tcp_pos[2]:.3f}]")


##################### MAIN FUNCTION #######################

def main(args=None):
    rclpy.init(args=args)
    arm_waypoints_node = None
    try:
        arm_waypoints_node = arm_waypoints()
        rclpy.spin(arm_waypoints_node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if arm_waypoints_node is not None:
                arm_waypoints_node.publish_zero()
        except Exception:
            pass
        if arm_waypoints_node is not None:
            arm_waypoints_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()