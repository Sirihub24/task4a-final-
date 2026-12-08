#!/usr/bin/env python3

'''
*****************************************************************************************
*
*                   ===============================================
*                         StrataCobot (SC) Theme (eYRC 2026-27)
*                   ===============================================
*
*  This script implements Task 3A (manipulation) of StrataCobot (SC) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          1877
# Author List:      Siri Mahantesh Kittur Math
# Filename:         task3B_manipulation.py
# Nodes:
#                   Publishing Topics  - [ /delta_joint_cmds, /package_lifted ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status, /ebot_at_arm,
#                                          /arm_status_detail,
#                                          /ur7e/end_effector/force_magnitude, /tf ]
#                   Services used      - [ /magnet (SetBool),
#                                          /ur_arm_controller/switch_controller,
#                                          /ur_arm_controller/unlock_protective_stop ]

# APPROACH
# --------
# Task 1B's motion core is kept (tool always pointing straight down, 3-DOF numeric IK, 1 cm
# Cartesian steps, delta_joint_controller, every joint speed <= 0.30 rad/s). Everything below
# comes from the UR7e Arm and Magnetic Tool manuals:
#
#   * UNFOLD FIRST. The start pose has the elbow only 0.349 rad from its -160 deg limit and a
#     straight-down command latches it. The first move is therefore a JOINT-SPACE move to a
#     tool-down pose with the elbow mid-range, and every planned path is checked against the
#     elbow limit.
#   * GUARDED PICK. The magnet face is 81 mm across, the ore's top face 101.6 mm, so the tool
#     must be centred within ~10 mm and parallel. The tool sits on a 10 mm spring, so the last
#     part of the descent runs slowly (the manual: 0.02 m/s coasts ~5 mm after the last command) and stops
#     the moment the force rises or /arm_status shows 12 (warning: contact). Then the coil is
#     energised. The guarded descent is slower still (0.01 m/s, ~2 mm coast).
#   * HELD CHECK ON THE RIGHT SIGNAL. /ur7e/end_effector/force_magnitude is ~0 N in free air and
#     ~1.47 N with an ore (0.15 kg) hanging on the tool - it only shows the ore once it is lifted
#     clear. So the lift stops 8 cm up and the force is read there: inside the ore band = held,
#     otherwise the coil is released and the pick is retried a few mm off in x / y.
#   * Container drops come from CONTAINER_DROP (measured from the world, see below).
#   * SPEED TUNING (after the first complete 3A run, 375.7 s, no penalties): shorter guarded descent
#     (3 cm at 0.015 m/s, ~3.5 mm coast, inside the 10 mm spring), shorter dwells / held-check
#     settles, travel height 0.40 m (still >= 0.14 m between the held package and the eBot deck),
#     faster drop descent and 0.12 m/s cruise (speed guard stays at 0.135 m/s).
#   * FAST PROFILE (second pass, 327 s run): the UR7e manual's hard cap is 0.60 rad/s per joint, so
#     travel runs at up to 0.50 rad/s / 0.22 m/s. Everything that touches something stays slow:
#     approach to the pre-contact point 0.10 m/s, guarded descent 0.015 m/s, last 3 cm of a drop
#     0.10 m/s. Ores get one held check (at 8 cm); the package keeps both, the second one releases
#     the eBot. Dwell / settle times trimmed.
#   * 150 s PROFILE: joints up to 0.55 rad/s, travel 0.30 m/s, ores carried at 0.30 m (package 0.40),
#     container release 2.5 cm higher (the ore falls into the bin), approach 0.15 m/s, guarded
#     descent 2.5 cm at 0.02 m/s (~5 mm coast, inside the 10 mm spring), all waits cut.
#   * MAX PROFILE (experimental, after the 177.3 s run): every joint may run at 0.57 rad/s at the
#     same time (per-joint cap instead of a norm cap), travel 0.45 m/s, approach 0.20 m/s. The
#     guarded touch-down (0.02 m/s) and the keep-out zones are unchanged.
#   * STOP TAILS (after the 172.8 s run): every stop used to creep in exponentially (gain 1.5,
#     floor 0.03 rad/s, finish at 0.004 rad), ~2.3 s per stop and three stops per item. Now gain 2.0,
#     floor 0.06 rad/s, finish at 0.012 rad, at most one drop trim: ~1 s per stop, <= ~7 mm overshoot.
#   * ABSOLUTE MAX (experimental): travel 0.50 m/s, approach 0.30, lift 0.20, drop 0.25 m/s, ores carried
#     at 0.25 m, minimum waits. Unchanged: 0.02 m/s touch-down, 0.57 rad/s joint cap, keep-out zones.
#   * Protective stops (20..23, each costs 2.5): unlock, immediately retreat (up for a contact
#     stop, towards the unfolded pose otherwise) inside the 5 s recovery window, then re-plan the
#     same ore. After MAX_STOPS_PER_ORE stops on one ore it is abandoned.
#
# NEW FOR TASK 3A - the ore package on the eBot:
#   * The arm sorts the ores as in Task 2A. The planner publishes /ebot_at_arm (latched Bool) once
#     the eBot stands still beside the arm; perception then publishes the 'ore_package' transform.
#   * ORDER: the four ores are sorted FIRST. Only when every ore is in its container does the arm
#     pick the package from the eBot (the eBot waits beside the arm until then). If the eBot is not
#     there yet when the ores are done, the arm holds still and waits for it.
#   * The package is picked like an ore (guarded descent, coil, 8 cm lift + held check), but its held
#     band is the package's (~2.94 N) and its retries are wider (its top face is 178 x 140 mm).
#   * When the held check at the top of the lift passes (package clear of the eBot's mast), the arm
#     publishes /package_lifted = True (latched): the eBot drives home and perception stops
#     publishing the package. The package is then dropped in the crusher hopper (CRUSHER_DROP).


################### IMPORT MODULES #######################

import rclpy
import math
import time
from collections import deque

import tf2_ros
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from std_srvs.srv import Trigger, SetBool
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, Bool
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from diagnostic_msgs.msg import DiagnosticArray


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
ore_ids   = [1, 2]
EXPECTED_ORES = 4                 # four ores lie on the conveyor

# TCP (x, y, z) in base_link at the moment the magnet is released, per kind of ore.
# Derived from the installed world files (eyantra_kepler_world), not guessed:
#   * base_link origin (world) = (-0.597278, 1.8653, 0.8825) with the SAME axis directions as the
#     world (confirmed by the Task 2A run: ores on the conveyor read y_b < 0):
#         x_b = x_w + 0.597278,  y_b = y_w - 1.8653,  z_b = z_w - 0.8825
#   * cargo rover tray (collision mesh): bins separated at x_w = -1.352 | -1.096..-1.086 |
#     -0.779..-0.769 | -0.482; inner y_w 2.351..2.755; floor z_w 0.717; rim top z_w 0.850.
#   * Rulebook figure: the cab end of the rover (low x_w) is nearest the viewer, so
#     vanadinite = bin at x_w -1.224, malachite = -0.9325, azurite = -0.6255 (next to the arm).
#   * Release point: y_w 2.45 (inside the bin, >= 48 mm from the near wall), z = rim + 0.0762 (ore
#     height) + 0.03 m, so the bottom of the held ore clears the rim by about 3 cm.
CONTAINER_DROP = {
    'azurite_ore':    (-0.028, 0.585, 0.100),   # farthest container  (x_w -0.6255)
    'malachite_ore':  (-0.335, 0.585, 0.100),   # middle container    (x_w -0.9325)
    'vanadinite_ore': (-0.627, 0.585, 0.100),   # nearest container   (x_w -1.224)
}

# ---- Ore package (Task 3A) ----
PACKAGE_FRAME        = 'ore_package'
PACKAGE_KIND         = 'package'
EBOT_AT_ARM_TOPIC    = '/ebot_at_arm'       # planner -> True while the eBot waits beside the arm
PACKAGE_LIFTED_TOPIC = '/package_lifted'    # this node -> True once the package is held clear of the deck
ARM_NEAR_DONE_TOPIC  = '/arm_near_done'     # this node -> True: the eBot may now bring the package
RELEASE_AFTER_DROPS  = 1                    # the eBot sets off once this many ores are in their containers
                                            # (fallbacks: the last ore is started / every ore is done)
# TCP (x, y, z) in base_link when the coil is released over the crusher hopper. The crusher is BEHIND
# the base station (the -x side of base_link, the camera side). (-0.65, 0.00) is read off the
# reference run (the package lands at about the depth of the vanadinite bin, in line with the arm
# base). MEASURE IT from the world file exactly as CONTAINER_DROP was: hopper centre (x_w, y_w) ->
# x_b = x_w + 0.597278, y_b = y_w - 1.8653, and z = hopper rim z_w - 0.8825 + 0.0762 + 0.03.
# Run 1 at (-0.65, 0.00, 0.15) put the package ON the hopper's arm-side rim (critical collision):
# the opening starts beyond x_b -0.70 and the rim is higher than 0.07 m. Release past the rim and
# high (package bottom ~0.20 m above base_link), so it falls in and never touches the wall.
CRUSHER_DROP         = (-0.82, 0.00, 0.28)
PKG_HELD_MIN_N       = 2.3                  # N   package (0.30 kg) reads ~2.94 N
PKG_HELD_MAX_N       = 3.9
PKG_PICK_OFFSETS     = [(0.0, 0.0), (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015)]
PKG_MAX_ATTEMPTS     = 3                    # whole pick attempts (each with every offset) before giving up
PKG_REACH_R          = (0.20, 0.85)         # m   sanity window for the package's distance from the base axis
PACKAGE_WAIT_S       = 600.0                # s   with every ore done, wait this long for the package
# False: all four ores first, then the package (your order).  True: the official Task 3A flow - the
# package is picked at the first safe point after the eBot arrives, so the eBot drives home while
# the arm is still sorting and its last drive is no longer at the end of the run (~10-15 s faster).
PACKAGE_WHEN_READY   = False                # all four ores first, then the package (the eBot waits beside the arm)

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

# /arm_status (manual): 10-14 warnings (clear themselves), 20-23 latched critical = protective stop.
PROTECTIVE_CODES = (20, 21, 22, 23)
WARNING_COLLISION = 12
CODE_COLLISION = 22

# ---- UR7e kinematics (same as Task 1B; matches the logged TCP to < 1 mm) ----
UR_D     = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
UR_A     = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
UR_ALPHA = [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]
TOOL_OFFSET = 0.0204              # manual: tcp is 20.4 mm out along the tool axis from the flange

# ---- Posture ----
WRIST_2 = math.pi / 2
WRIST_3 = math.pi / 2
S_DOWN = -3.0 * math.pi / 2.0     # lift + elbow + wrist_1 for "tool straight down"; re-derived from the pose
TILT_TOL = 0.05                   # rad  tool counts as pointing down inside this

# Unfolded, tool-down pose: elbow mid-range. Lift / elbow are the manual's example pose
# (-1.20, -1.60); wrist_1 follows from the tool-down condition. FK of it: TCP (0.315, -0.133, 0.570).
READY_LIFT  = -1.20
READY_ELBOW = -1.60

# ---- Joint limits (manual: elbow +-160 deg = 2.7925 rad, the others +-360 deg) ----
ELBOW_MAX     = 2.60              # rad  planner keeps |elbow| below this (limit 2.7925)
JOINT_ABS_MAX = 6.00              # rad  planner keeps every joint below this (limit 6.283)

# ---- Heights (ABSOLUTE z in base_link) ----
TRAVEL_Z      = 0.30          # m  preferred height for x/y travel (set per item in build_ore_legs)
ORE_TRAVEL_Z  = 0.25          # m  ores: held ore bottom 0.22 m, well over the rover rim and the conveyor
PKG_TRAVEL_Z  = 0.40          # m  package: must stay >= 0.14 m clear of the eBot's deck
HOVER_MIN     = 0.06          # m  lowest hover allowed above a target
HOVER_STEP    = 0.02          # m  hover height is lowered in these steps if IK fails
UNFOLD_STEP   = 0.02          # rad  step of the joint-space unfold
MAX_Q_JUMP    = 0.30          # rad  larger jump between 1 cm steps = branch flip -> reject

# ---- Swing around the base ----
BASE_CLEARANCE = 0.30         # m   a straight travel leg passing closer than this to the base axis becomes an arc
R_SWING        = 0.32         # m   radius at which the arm turns between the belt and the containers
ARC_MIN_R      = 0.30         # m   an arc never goes closer to the base axis than this
SWEEP_DIR      = 'shortest'   # 'shortest' | 'ccw' | 'cw'  which way round the base the arc goes

# ---- Pick (Magnetic Tool manual) ----
PRE_CONTACT_H     = 0.025     # m   stop above the ore's top face, settle, then go slowly
PRESS_DEPTH       = 0.020     # m   guarded descent aims this far BELOW the estimated top face, so a depth estimate that is
                              #     too high still reaches the ore; it stops at the first contact, never at this depth
PICK_DESCEND_SPEED = 0.02     # m/s guarded descent. Coast after the last command = 0.15 s * v + v^2 / (2 * 0.09 m/s^2)
                              #     = 2 mm at 0.01 m/s (the same formula gives the manual's 5 mm at 0.02 m/s); the tool
                              #     spring has 10 mm of travel
CONTACT_N         = 0.35      # N   force above the pre-descent level = touching: stop descending (TUNE from the logged force)
CAPTURE_DWELL_S   = 0.15      # s   still, coil on, before lifting
LIFT_CHECK_H      = 0.08      # m   lift this far, stop, then read the force
LIFT_SPEED        = 0.20      # m/s first part of the lift
CHECK_SETTLE_S    = 0.3       # s   stand still before reading the force (an ore that is going to
                              #     slip off the magnet does so within about a second)
CHECK_WINDOW      = 30        # force samples (100 Hz) averaged for the held check
HELD_MIN_N        = 0.9       # N   ore (0.15 kg) reads ~1.47 N
HELD_MAX_N        = 2.2       # N   (the 0.30 kg package reads ~2.94 N: see PKG_HELD_*)
# NOTE: the force reading is NOT reliable while the arm moves (it reads 0 N going up and 2-4 N going
# sideways or down with the ore held, and 0.7-2 N with no ore at all). It is only read while the
# arm stands still: after the 8 cm lift and again when the lift reaches its hover height.
APPROACH_SPEED    = 0.30      # m/s the last leg down to the pre-contact point (stops 3 cm over the item)
PICK_OFFSETS      = [(0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008)]   # x / y retries (m)

# ---- Drop ----
SLOW_ZONE         = 0.03      # m   last part of the descent into the container is slow
DROP_SPEED        = 0.25      # m/s
DROP_SETTLE_S     = 0.10      # s   stay still after releasing so the ore falls clear

# ---- Motion limits (UR7e manual: any joint over 0.60 rad/s and the WHOLE message is dropped) ----
TCP_SPEED_TARGET  = 0.50      # m/s   normal legs
TCP_SPEED_GUARD   = 0.65     # m/s   measured above this -> slow down
JOINT_NORM_MAX    = 0.55      # rad/s  (kept for reference; the cap below is per joint)
JOINT_MAX_EACH    = 0.59      # rad/s  every joint may run at up to this at once (hard cap 0.60: a command over it is dropped whole)
JOINT_SPEED_MIN   = 0.06      # rad/s  floor of the final approach (was 0.03: a 0.5 s crawl per stop)
KP_JOINT          = 2.0         # final-approach gain (was 1.5; 3.0 overshoots ~2 cm if the servo lags 0.2 s)
PATH_STEP_CART    = 0.01      # m     spacing of Cartesian legs
LOOKAHEAD         = 4         # path points to aim ahead
SEARCH_WINDOW     = 40
CONTROL_PERIOD_S  = 0.025     # 40 Hz (the servo needs >= 20 Hz)

# ---- Arrival ----
JOINT_TOL     = 0.004
LEG_END_TOL   = 0.03          # plain legs: switch to the next leg when this close
SETTLE_TOL    = 0.012         # 'settle' legs (descend to pre-contact, 8 cm lift, hover): ~5 mm at the TCP is plenty
DROP_TOL      = 0.012         # 'drop' legs: the container / hopper is far larger than this
DROP_POS_TOL  = 0.04          # drop: the container is large, no need to be exact
MAX_TRIMS     = 1

# ---- Fault handling ----
FROZEN_TICKS       = 80       # 2 s with no progress
MAX_STOPS_PER_ORE  = 2        # protective stops tolerated on one ore before it is abandoned
RETREAT_UP         = 0.06     # m   after a contact stop
RETREAT_SPEED      = 0.03     # m/s
RELATCH_S          = 1.0      # s   status still critical this long during a retreat -> unlock again

# ---- Reading the ores from tf ----
ORE_WAIT_TIMEOUT   = 15.0     # s  wait for all ores to appear before the arm starts (an ore hidden by
                              #    the arm is picked up later by a re-scan of the tf tree)
FINAL_WAIT_S       = 10.0     # s  when fewer than EXPECTED_ORES were found: wait this long at the end for more
ORE_SAMPLE_SECONDS = 0.6      # s  sample the transforms this long and take the median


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
    """Direction the magnet points (unit vector, base_link). Down = (0, 0, -1)."""
    T = fk_full(q)
    return (T[0][2], T[1][2], T[2][2])


def arm_q(pan, lift, elbow, S):
    """Full joint vector with constant tool pitch (wrist_1 = S - lift - elbow)."""
    return [pan, lift, elbow, S - lift - elbow, WRIST_2, WRIST_3]


def q_within_limits(q):
    """True when the pose keeps clear of the joint limits (elbow +-160 deg, the rest +-360 deg)."""
    return abs(q[2]) <= ELBOW_MAX and all(abs(v) <= JOINT_ABS_MAX for v in q)


def tool_down_S(S0):
    """The 'tool straight down' value of lift+elbow+wrist_1 nearest to S0 (period 2*pi)."""
    return math.pi / 2 + 2 * math.pi * round((S0 - math.pi / 2) / (2 * math.pi))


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


def _follow_points(points, x_seed, S):
    """IK along a list of TCP points. Returns (path, x_end, ok); ok is False on an IK failure, a
    branch jump or a pose too close to a joint limit."""
    x, path, all_ok = list(x_seed), [], True
    prev_q = arm_q(x[0], x[1], x[2], S)
    for t in points:
        x, ok = solve_ik(t, x, S)
        q = arm_q(x[0], x[1], x[2], S)
        if jdist(q, prev_q) > MAX_Q_JUMP or not q_within_limits(q):
            ok = False
        all_ok = all_ok and ok
        path.append(q)
        prev_q = q
    return path, x, all_ok


def cartesian_line(pa, pb, x_seed, S, step=PATH_STEP_CART):
    """Straight TCP line pa -> pb solved with IK at tool pitch S. Returns (path, x_end, ok)."""
    L = math.dist(pa, pb)
    n = max(1, int(math.ceil(L / step)))
    pts = [[pa[k] + (pb[k] - pa[k]) * i / n for k in range(3)] for i in range(1, n + 1)]
    return _follow_points(pts, x_seed, S)


def _min_dist_to_axis(pa, pb):
    """Smallest distance from the base z-axis to the straight segment pa -> pb (in the xy plane)."""
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.hypot(pa[0], pa[1])
    t = max(0.0, min(1.0, -(pa[0] * dx + pa[1] * dy) / L2))
    return math.hypot(pa[0] + t * dx, pa[1] + t * dy)


def travel_line(pa, pb, x_seed, S, step=PATH_STEP_CART):
    """
    Travel from pa to pb. A straight line if it stays clear of the base column, otherwise an
    ARC around the base axis (angle, radius and height all interpolated).
    """
    if _min_dist_to_axis(pa, pb) >= BASE_CLEARANCE:
        return cartesian_line(pa, pb, x_seed, S, step)

    ra, rb = math.hypot(pa[0], pa[1]), math.hypot(pb[0], pb[1])
    ta, tb = math.atan2(pa[1], pa[0]), math.atan2(pb[1], pb[0])
    dth = (tb - ta + math.pi) % (2 * math.pi) - math.pi          # shortest signed sweep
    if SWEEP_DIR == 'ccw' and dth < 0.0:
        dth += 2 * math.pi
    elif SWEEP_DIR == 'cw' and dth > 0.0:
        dth -= 2 * math.pi

    arc_len = abs(dth) * 0.5 * (ra + rb)
    L = max(arc_len, abs(rb - ra), abs(pb[2] - pa[2]))
    n = max(1, int(math.ceil(L / step)))
    pts = []
    for i in range(1, n + 1):
        t = i / n
        r = max(ra + (rb - ra) * t, ARC_MIN_R)
        th = ta + dth * t
        pts.append([r * math.cos(th), r * math.sin(th), pa[2] + (pb[2] - pa[2]) * t])
    pts[-1] = [pb[0], pb[1], pb[2]]
    return _follow_points(pts, x_seed, S)


def pan_arc(pa, theta_end, x_seed, S, step=PATH_STEP_CART):
    """Swing pa round the base axis to angle theta_end at constant radius and height: only the
    shoulder pan joint turns (lift and elbow keep their angles).
    The sweep takes the short way round (over the base plate, like the reference video)."""
    r = max(math.hypot(pa[0], pa[1]), ARC_MIN_R)
    ta = math.atan2(pa[1], pa[0])
    dth = (theta_end - ta + math.pi) % (2 * math.pi) - math.pi
    if SWEEP_DIR == 'ccw' and dth < 0.0:
        dth += 2 * math.pi
    elif SWEEP_DIR == 'cw' and dth > 0.0:
        dth -= 2 * math.pi
    if abs(dth) * r < 0.5 * step:
        return [], list(x_seed), True
    n = max(1, int(math.ceil(abs(dth) * r / step)))
    pts = [[r * math.cos(ta + dth * i / n), r * math.sin(ta + dth * i / n), pa[2]]
           for i in range(1, n + 1)]
    return _follow_points(pts, x_seed, S)


def unfold_path(q_start, S_tool_down):
    """
    Joint-space move from q_start to the unfolded tool-down pose (elbow mid-range). The pan stays
    where it is. Returns (path, ok).
    """
    q_goal = [q_start[0], READY_LIFT, READY_ELBOW,
              S_tool_down - READY_LIFT - READY_ELBOW, WRIST_2, WRIST_3]
    n = max(1, int(math.ceil(max(abs(q_goal[k] - q_start[k]) for k in range(6)) / UNFOLD_STEP)))
    path = [[q_start[k] + (q_goal[k] - q_start[k]) * i / n for k in range(6)] for i in range(1, n + 1)]
    ok = all(abs(q[2]) <= ELBOW_MAX or abs(q[2]) <= abs(q_start[2]) for q in path)
    return path, ok


def _hover_point(wp, hover_z, inset):
    """Hover point above wp at absolute height hover_z; inset > 0 also moves it toward the base."""
    r = math.hypot(wp[0], wp[1])
    k = 0.0 if r < 1e-6 else inset / r
    return (wp[0] * (1.0 - k), wp[1] * (1.0 - k), hover_z)


SWING_MIN_Z   = 0.18          # m  a joint-space swing never takes the TCP below this ...
SWING_Z_DIP   = 0.04          # m  ... nor more than this below the lower of its two ends
SWING_MIN_R   = 0.25          # m  ... nor closer than this to the base axis
# Keep-out zones for swings (base_link). Set per item in build_ore_legs.
EBOT_ZONE     = (0.15, 0.55)  # x > 0.15 and |y| < 0.55: the parked eBot (+ package) in front of the arm
EBOT_ZONE_MIN_Z = 0.42        # m  a swing carrying an ore stays this high there (ore bottom > package top + 0.08)
REAR_ZONE     = (-0.55, 0.40) # x < -0.55 and |y| < 0.40: crusher hopper and camera mount behind the base
REAR_FORBIDDEN = True         # ores never swing through it (the package goes there on purpose)
VIA_REAR      = (-0.38, 0.0)  # via point close behind the base for a swing that broke a zone


def _swing_point_ok(tcp):
    x, y, z = tcp
    if x > EBOT_ZONE[0] and abs(y) < EBOT_ZONE[1] and z < EBOT_ZONE_MIN_Z:
        return False
    if REAR_FORBIDDEN and x < REAR_ZONE[0] and abs(y) < REAR_ZONE[1]:
        return False
    return True


def joint_swing(x, pa, pb, S):
    '''
    FAST travel: one straight line in JOINT space from the current pose to the IK solution above
    the target (tool kept straight down: wrist_1 follows lift / elbow). Every joint moves at once,
    so it takes as long as the largest joint move. Rejected (None) if any point leaves the joint
    range, dips too low, or passes too close to the base column.
    '''
    ta, tb = math.atan2(pa[1], pa[0]), math.atan2(pb[1], pb[0])
    dth = (tb - ta + math.pi) % (2 * math.pi) - math.pi
    xb, ok = solve_ik(pb, [x[0] + dth, x[1], x[2]], S)
    if not ok:
        return None, x
    qa, qb = arm_q(x[0], x[1], x[2], S), arm_q(xb[0], xb[1], xb[2], S)
    if not (q_within_limits(qa) and q_within_limits(qb)):
        return None, x
    path = _joint_line(qa, qb)
    floor = max(SWING_MIN_Z, min(pa[2], pb[2]) - SWING_Z_DIP)
    for q in path:
        tcp = fk_pos(q)
        if (not q_within_limits(q) or tcp[2] < floor
                or math.hypot(tcp[0], tcp[1]) < SWING_MIN_R
                or not _swing_point_ok(tcp)
                or abs(tool_z_axis(q)[2] + 1.0) > 0.01):
            return None, x
    return path, list(xb)


def _plan_waypoint(prev_pos, x, wp, hover_z, inset, rise_to, S):
    """
    Plan rise (optional) -> travel -> descend for one target.
    rise_to = point to rise to first (the hover of the place we are leaving), or None.
    Returns (segments, x_end, ok, hover_pos).
    """
    segs, ok_all = [], True
    cur = prev_pos
    if rise_to is not None:
        path, x, ok = cartesian_line(cur, rise_to, x, S)
        ok_all = ok_all and ok
        segs.append(('rise', path))
        cur = rise_to
    hover = _hover_point(wp, hover_z, inset)
    # FAST: a single joint-space swing straight to the point above the target, when it is safe
    path, x_sw = joint_swing(x, cur, hover, S)
    if path is None:
        # two swings through a point close behind the base (over the arm's own platform)
        via = (VIA_REAR[0], VIA_REAR[1], max(cur[2], hover[2]))
        p1, x1 = joint_swing(x, cur, via, S)
        if p1 is not None:
            p2, x2 = joint_swing(x1, via, hover, S)
            if p2 is not None:
                path, x_sw = p1 + p2, x2
    if path is not None:
        segs.append(('travel', path))
        x = x_sw
        path, x, ok = cartesian_line(hover, wp, x, S)
        ok_all = ok_all and ok
        segs.append(('descend', path))
        return segs, x, ok_all, hover
    # 0) fold in: pull the tool back to R_SWING from the base axis (like the reference video, the
    #    ore is carried close to the base while the arm turns)
    r_cur = math.hypot(cur[0], cur[1])
    if r_cur > R_SWING + 0.03 and abs(math.atan2(cur[1], cur[0]) - math.atan2(hover[1], hover[0])) > 0.15:
        k = R_SWING / r_cur
        fold = (cur[0] * k, cur[1] * k, cur[2])
        path, x, ok = cartesian_line(cur, fold, x, S)
        ok_all = ok_all and ok
        segs.append(('travel', path))
        cur = fold
    # 1) pan only: swing round the base at the current radius and height
    path, x, ok = pan_arc(cur, math.atan2(hover[1], hover[0]), x, S)
    ok_all = ok_all and ok
    if path:
        segs.append(('travel', path))
        a = path[-1]
        cur = fk_pos(a)
    # 2) reach: radial move (and any height change) to the point above the target
    path, x, ok = cartesian_line(cur, hover, x, S)
    ok_all = ok_all and ok
    segs.append(('travel', path))
    path, x, ok = cartesian_line(hover, wp, x, S)
    ok_all = ok_all and ok
    segs.append(('descend', path))
    return segs, x, ok_all, hover


def _hover_candidates(wp):
    """
    Preferred: straight above the target at TRAVEL_Z, then lower and lower.
    Fallback near the reach limit: a bit toward the base.  Returns list of (hover_z, inset).
    """
    c = []
    z = TRAVEL_Z
    while z >= wp[2] + HOVER_MIN - 1e-9:
        c.append((z, 0.0))
        z -= HOVER_STEP
    for inset in (0.04, 0.08, 0.12, 0.16):
        c.append((min(TRAVEL_Z, wp[2] + 0.12), inset))
    return c


def plan_to_target(cur, x, target, S, rise_from=None):
    """
    Try hover heights from high to low until the whole rise -> fold -> turn -> unfold -> descend plan
    is reachable. The preferred way is the one in the reference video (fold in to R_SWING, turn the
    short way round); if that is not reachable, the other direction and wider turning radii are tried.
    rise_from = hover point to rise to first; if None and the arm is lower than the candidate hover,
    it rises straight up from where it is.
    Returns (segs, x_end, hover, ok).
    """
    global SWEEP_DIR, R_SWING
    sd0, rs0 = SWEEP_DIR, R_SWING
    last = None
    try:
        for rs in (rs0, 0.42, 0.55):
            for sd in (sd0, 'ccw', 'cw'):
                if rs != rs0 and sd != sd0:
                    continue
                SWEEP_DIR, R_SWING = sd, rs
                for hz, inset in _hover_candidates(target):
                    rise_to = rise_from
                    if rise_to is None and cur[2] < hz - 0.01:
                        rise_to = (cur[0], cur[1], hz)
                    segs, x_end, ok, hover = _plan_waypoint(cur, x, target, hz, inset, rise_to, S)
                    if last is None:
                        last = (segs, x_end, hover)
                    if ok:
                        return segs, x_end, hover, True
    finally:
        SWEEP_DIR, R_SWING = sd0, rs0
    return last[0], last[1], last[2], False


def _split_tail(path, metres):
    """Split a straight leg into a long head and a final part of about `metres` (the slow part)."""
    n_slow = int(round(metres / PATH_STEP_CART))
    if len(path) <= n_slow + 2:
        return [], path
    return path[:-n_slow], path[-n_slow:]


HOME_MIN_Z = 0.30        # m  the TCP must stay at least this high while the arm swings home
HOME_MIN_R = 0.25        # m  ... and at least this far from the base axis


def _joint_line(qa, qb):
    n = max(1, int(math.ceil(max(abs(qb[k] - qa[k]) for k in range(6)) / UNFOLD_STEP)))
    return [[qa[k] + (qb[k] - qa[k]) * i / n for k in range(6)] for i in range(1, n + 1)]


def build_home_legs(q_start, q_home):
    """
    Back to the pose the run started in. Two joint-space moves:
      1. from the tool-down hover: swing the pan to the start pan and open/close lift + elbow to
         the unfolded READY pose (the tool stays pointing down and high above everything),
      2. fold from READY to the start pose (the reverse of the unfold at the beginning).
    Every point is checked: elbow range, TCP height and distance from the base axis.
    Returns (legs, ok, info).
    """
    S0 = q_start[1] + q_start[2] + q_start[3]
    S = tool_down_S(S0)
    if abs(S0 - S) > TILT_TOL:
        return [], False, ['home: the tool is not pointing down, not moving home']
    q_ready = [q_home[0], READY_LIFT, READY_ELBOW, S - READY_LIFT - READY_ELBOW, WRIST_2, WRIST_3]
    p1 = _joint_line(q_start, q_ready)
    p2 = _joint_line(q_ready, q_home)
    for q in p1:
        tcp = fk_pos(q)
        if abs(q[2]) > ELBOW_MAX or abs(q[0]) > JOINT_ABS_MAX:
            return [], False, ['home: swing leaves the joint range']
        if tcp[2] < HOME_MIN_Z or math.hypot(tcp[0], tcp[1]) < HOME_MIN_R:
            return [], False, [f'home: swing would pass too low or too close to the base {tuple(round(v, 2) for v in tcp)}']
    legs = [{'name': 'home: swing over the base', 'path': p1, 'kind': 'settle',
             'speed': TCP_SPEED_TARGET, 'check_held': False},
            {'name': 'home: fold to the start pose', 'path': p2, 'kind': 'settle',
             'speed': TCP_SPEED_TARGET, 'check_held': False}]
    return legs, True, []


def build_ore_legs(q_start, ore, stage, xy_offset=(0.0, 0.0)):
    """
    Plan everything left to do for ONE ore from the CURRENT joint state.
      stage == 'pick'  : unfold if needed, go to the ore, guarded pick, lift 8 cm (held check),
                         lift clear, carry to its container, drop, rise.
      stage == 'carry' : the ore is already held: lift, carry, drop, rise.
    leg = {'name', 'path', 'kind', 'speed', 'check_held'}
      kind: 'move' (switch on LEG_END_TOL) | 'settle' (stop on the target) | 'guard' (descend until
            contact) | 'drop' (stop on the target, release the coil)
    Returns (legs, ok, info). ok False means part of it is unreachable -> skip the ore.
    """
    global S_DOWN, TRAVEL_Z, EBOT_ZONE_MIN_Z, REAR_FORBIDDEN
    S0 = q_start[1] + q_start[2] + q_start[3]
    S_DOWN = tool_down_S(S0)
    is_pkg = ore['type'] == PACKAGE_KIND
    TRAVEL_Z = PKG_TRAVEL_Z if is_pkg else ORE_TRAVEL_Z
    EBOT_ZONE_MIN_Z = 0.0 if is_pkg else 0.42       # the package job goes TO the eBot / crusher
    REAR_FORBIDDEN = not is_pkg

    nm = ore['name']
    legs, info = [], []
    x = [q_start[0], q_start[1], q_start[2]]

    def add(name, path, kind='move', speed=TCP_SPEED_TARGET, check_held=False):
        if path:
            legs.append({'name': name, 'path': path, 'kind': kind, 'speed': speed,
                         'check_held': check_held})

    # ---- unfold (joint space) unless the tool already points down ----
    if abs(S0 - S_DOWN) > TILT_TOL or abs(q_start[4] - WRIST_2) > TILT_TOL or abs(q_start[5] - WRIST_3) > TILT_TOL:
        path, ok = unfold_path(q_start, S_DOWN)
        if not ok:
            return [], False, ['unfold would leave the elbow range']
        add('unfold to tool-down pose', path, 'settle')
        q_ready = path[-1]
        x = [q_ready[0], q_ready[1], q_ready[2]]
        cur = fk_pos(q_ready)
    else:
        cur = fk_pos(q_start)

    rise_from = None
    x_start = list(x)

    # ---- go to the ore and pick it ----
    if stage == 'pick':
        top = (ore['pos'][0] + xy_offset[0], ore['pos'][1] + xy_offset[1], ore['pos'][2])
        P_pre = (top[0], top[1], top[2] + PRE_CONTACT_H)
        P_deep = (top[0], top[1], top[2] - PRESS_DEPTH)
        segs, x, hover_p, ok = plan_to_target(cur, x, P_pre, S_DOWN)
        if not ok and not legs:
            # Not reachable from here (e.g. high package seen from a far container hover): go to the
            # unfolded READY pose first (joint space, pan unchanged), then plan again from there.
            q_now = arm_q(x_start[0], x_start[1], x_start[2], S_DOWN)
            path_r, ok_r = unfold_path(q_now, S_DOWN)
            if ok_r and path_r:
                xr = [path_r[-1][0], path_r[-1][1], path_r[-1][2]]
                segs2, x2, hover2, ok2 = plan_to_target(fk_pos(path_r[-1]), xr, P_pre, S_DOWN)
                if ok2:
                    add(f'{nm}: to the ready pose first', path_r, 'settle')
                    segs, x, hover_p, ok = segs2, x2, hover2, ok2
                    info.append(f'{nm}: planned via the ready pose')
        if not ok:
            return [], False, [f'{nm}: ore at ({top[0]:.3f}, {top[1]:.3f}, {top[2]:.3f}) not reachable']
        for kind, path in segs:
            if kind == 'rise':
                add(f'{nm}: rise', path)
            elif kind == 'travel':
                add(f'{nm}: to above ore', path)
            else:
                add(f'{nm}: descend', path, 'settle', APPROACH_SPEED)   # stand still just above the ore
        path, x, ok = cartesian_line(P_pre, P_deep, x, S_DOWN)
        if not ok:
            return [], False, [f'{nm}: guarded descent not reachable']
        add(f'{nm}: guarded descent', path, 'guard', PICK_DESCEND_SPEED)
        info.append(f'{nm}: pick hover z={hover_p[2]:.2f} m, offset ({xy_offset[0]*1000:.0f}, {xy_offset[1]*1000:.0f}) mm')
        cur = P_deep
        rise_from = hover_p

    # ---- carry to the container and drop ----
    D = ore['drop']
    segs, x, hover_d, ok = plan_to_target(cur, x, D, S_DOWN, rise_from)
    if not ok:
        return [], False, [f'{nm}: container drop point {D} not reachable']
    first = True
    for kind, path in segs:
        if kind == 'rise':
            if first and stage == 'pick':
                n_chk = int(round(LIFT_CHECK_H / PATH_STEP_CART))
                head, rest = path[:n_chk], path[n_chk:]
                add(f'{nm}: lift {LIFT_CHECK_H*100:.0f} cm', head, 'settle', LIFT_SPEED, check_held='lift')
                if ore['type'] == 'package':
                    add(f'{nm}: lift clear', rest, 'settle', TCP_SPEED_TARGET, check_held='hover')
                else:
                    add(f'{nm}: lift clear', rest)          # ores: one held check (at 8 cm) is enough
            else:
                add(f'{nm}: lift', path)
        elif kind == 'travel':
            add(f'{nm}: carry to container', path)
        else:
            fast, slow = _split_tail(path, SLOW_ZONE)
            add(f'{nm}: descend into container', fast, 'move', APPROACH_SPEED)   # downward: proven speed
            add(f'{nm}: release', slow, 'drop', DROP_SPEED)
        first = False
    info.append(f'{nm}: drop hover z={hover_d[2]:.2f} m')

    # ---- rise clear of the container ----
    path, x, ok = cartesian_line(D, hover_d, x, S_DOWN)
    add(f'{nm}: rise from container', path)
    return legs, ok, info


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
    biggest = max(abs(d) for d in direction)
    s_max = min(JOINT_MAX_EACH / max(biggest, 1e-6), tcp_speed * speed_scale / max(gain, 1e-3))
    s = min(KP_JOINT * d_end, s_max) if hold_leg else s_max
    s = max(s, min(JOINT_SPEED_MIN, s_max))
    return [d * s for d in direction], idx, d_end, s, gain


##################### CLASS DEFINITION #######################

class ore_sorter(Node):

    def __init__(self):

        super().__init__(
            'ore_sorter_node',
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
            Int32, '/arm_status', self.armstatuscb, 20)
        self.detail_sub = self.create_subscription(
            DiagnosticArray, '/arm_status_detail', self.armdetailcb, 10)
        self.force_sub = self.create_subscription(
            Float32, '/ur7e/end_effector/force_magnitude', self.forcecb, 50)
        self.last_reason = ''

        ############ HANDOVER WITH THE eBot (latched Bool topics) ############
        latched_qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                                 reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.at_arm_sub = self.create_subscription(
            Bool, EBOT_AT_ARM_TOPIC, self.ebotatarmcb, latched_qos)
        self.lifted_pub = self.create_publisher(Bool, PACKAGE_LIFTED_TOPIC, latched_qos)
        self.near_done_pub = self.create_publisher(Bool, ARM_NEAR_DONE_TOPIC, latched_qos)

        ############ SERVICE CLIENTS ############
        self.switch_cli = self.create_client(
            SwitchController, f'{servo_ns}/switch_controller')
        self.unlock_cli = self.create_client(
            Trigger, f'{servo_ns}/unlock_protective_stop')
        self.magnet_cli = self.create_client(SetBool, '/magnet')

        ############ TF (ore positions from the perception node) ############
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        ############ FEEDBACK ############
        self.tcp_pos      = None
        self.joint_angles = None
        self.arm_status   = None
        self.force        = None
        self.force_hist   = deque(maxlen=200)

        ############ ORE QUEUE / STATE ############
        self.ore_queue   = []          # [{'name', 'type', 'pos', 'drop'}]
        self.given_up    = []          # names of ores skipped or given up (second chance at the end)
        self.retry_pass  = 0
        self.final_wait_t0 = None
        self.home_q      = None
        self.homed       = False
        self.ore_i       = 0
        self.stage       = 'pick'      # 'pick' -> 'carry' -> 'dropped'
        self.finished    = False
        self.n_picked    = 0
        self.n_dropped   = 0
        self.total_stops = 0
        self.ore_stops   = 0
        self.pick_try    = 0
        self.check_kind  = 'lift'

        ############ ORE PACKAGE STATE ############
        self.ebot_at_arm    = False
        self.pkg_state      = 'waiting'  # 'waiting' -> 'queued' -> 'done' | 'failed'
        self.pkg_attempts   = 0
        self.pkg_lifted_sent = False
        self.near_done_sent = False
        self.ores_started = 0
        self.ores_dropped = 0                     # ores released into their containers
        self.pkg_wait_t0    = None
        self.pkg_last_log   = 0.0

        ############ PROTECTIVE STOP STATE ############
        self.prev_status   = 0
        self.stop_phase    = None      # None | 'unlock' | 'retreat'
        self.stop_code     = 0
        self.unlock_ok     = False
        self.recovering    = False
        self.crit_since    = None

        ############ LEG TRACKING ############
        self.legs             = []
        self.leg_i            = 0
        self.path_idx         = 0
        self.trim_count       = 0

        ############ ACTION STATE ############
        self.act_state   = None        # None | 'capture' | 'check' | 'release'
        self.act_t0      = None
        self.leg_base    = 0.0         # force when the current leg started
        self.lost_since  = None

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
        self._check_model()

        missing = [t for t in ore_types if CONTAINER_DROP.get(t) is None]
        if missing:
            self.get_logger().error(
                f'CONTAINER_DROP is not filled in for {missing}. The arm will NOT move: '
                f'put the measured container drop points (base_link) in CONTAINER_DROP.')
            self.finished = True
        else:
            self.get_logger().info(f'--- STARTUP: reading the ore transforms from tf (crusher drop {CRUSHER_DROP}) ---')
            self._collect_ores()
            if not self.ore_queue:
                self.get_logger().error('No ore transforms found. Is task2A_perception.py running?')
                self.finished = True

        self.get_logger().info('--- STARTUP: unlocking any latched safety state ---')
        self._blocking_unlock()

        self.get_logger().info('--- STARTUP: making sure delta_joint_controller is active ---')
        self._blocking_switch_to_joint()

        self.get_logger().info('--- STARTUP: magnet off ---')
        self._blocking_magnet(False)

        self.timer = self.create_timer(CONTROL_PERIOD_S, self.process_ores)
        self.get_logger().info('=== Node ready. ===')


    # ==================================================================
    # CALLBACKS
    # ==================================================================

    def tcpposecb(self, data):
        p = data.pose.position
        self.tcp_pos = (p.x, p.y, p.z)

    def jointstatecb(self, data):
        # /joint_states is in ALPHABETICAL order, not chain order: index by name
        try:
            self.joint_angles = [data.position[data.name.index(j)] for j in joint_names]
        except (ValueError, IndexError):
            self.joint_angles = None

    def armstatuscb(self, data):
        if self.arm_status != data.data:
            self.get_logger().info(f'arm_status: {self.arm_status} -> {data.data}')
        self.arm_status = data.data

    def armdetailcb(self, data):
        # DiagnosticArray -> one DiagnosticStatus 'ur_arm_controller: safety' whose values hold
        # code / latched / latched_reason ... Log the reason whenever it changes.
        try:
            for st in data.status:
                vals = {kv.key: kv.value for kv in st.values}
                reason = vals.get('latched_reason', '')
                if reason and reason != '-' and reason != self.last_reason:
                    self.last_reason = reason
                    self.get_logger().warn(f'[arm_status_detail] {reason}')
        except Exception:
            pass

    def ebotatarmcb(self, data):
        if data.data and not self.ebot_at_arm:
            self.get_logger().info('eBot reports it is beside the arm with the package.')
        self.ebot_at_arm = bool(data.data)

    def forcecb(self, data):
        self.force = float(data.data)
        self.force_hist.append(self.force)

    def force_mean(self, n=10):
        h = list(self.force_hist)[-n:]
        return sum(h) / len(h) if h else 0.0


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

    def _check_model(self):
        """The forward kinematics must reproduce /tcp_pose_raw, otherwise every target is off."""
        if self.tcp_pos is None or self.joint_angles is None:
            return
        model = fk_pos(self.joint_angles)
        err = math.dist(model, self.tcp_pos)
        if err > 0.005:
            self.get_logger().error(
                f'Kinematic model mismatch: FK {tuple(round(v, 4) for v in model)} vs '
                f'/tcp_pose_raw {tuple(round(v, 4) for v in self.tcp_pos)} ({err*1000:.1f} mm). '
                f'Check TOOL_OFFSET / the DH table before trusting this run.')
        else:
            self.get_logger().info(f'Kinematic model check OK ({err*1000:.1f} mm).')
        if self.home_q is None:
            self.home_q = list(self.joint_angles)
            self.get_logger().info('Start pose saved: the arm returns here when every ore is sorted.')

    def _lookup_ore(self, name):
        try:
            tf = self.tf_buffer.lookup_transform(base_frame, name, rclpy.time.Time())
        except Exception:
            return None
        t = tf.transform.translation
        return (t.x, t.y, t.z)

    def _collect_ores(self):
        """
        Wait until the perception node publishes the ores, then sample them for a moment and keep
        the per-axis median. Done BEFORE the arm moves, so it can never hide an ore from the camera.
        """
        names = [(t, f'{t}_{i}') for t in ore_types for i in ore_ids]
        samples = {n: [] for _, n in names}
        t_start = time.monotonic()
        t_full = None
        while time.monotonic() - t_start < ORE_WAIT_TIMEOUT:
            rclpy.spin_once(self, timeout_sec=0.1)
            for _, n in names:
                p = self._lookup_ore(n)
                if p is not None:
                    samples[n].append(p)
            n_found = sum(1 for _, n in names if samples[n])
            if n_found >= EXPECTED_ORES and t_full is None:
                t_full = time.monotonic()
            if t_full is not None and time.monotonic() - t_full >= ORE_SAMPLE_SECONDS:
                break

        def med(v):
            v = sorted(v)
            return v[len(v) // 2]

        for t, n in names:
            if not samples[n]:
                continue
            pos = tuple(med([s[k] for s in samples[n]]) for k in range(3))
            self.ore_queue.append({'name': n, 'type': t, 'pos': pos, 'drop': CONTAINER_DROP[t]})
            self.get_logger().info(
                f'ore {n}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) -> drop {CONTAINER_DROP[t]}')
        if len(self.ore_queue) < EXPECTED_ORES:
            self.get_logger().warn(
                f'Only {len(self.ore_queue)} of {EXPECTED_ORES} ores found; continuing with those.')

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

    def _blocking_magnet(self, on):
        if not self.magnet_cli.wait_for_service(timeout_sec=10.0):
            self.get_logger().error('/magnet service not available.')
            return
        req = SetBool.Request()
        req.data = on
        future = self.magnet_cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)


    # ==================================================================
    # ASYNC SERVICES (called from the timer callback: never block here)
    # ==================================================================

    def _set_magnet(self, on):
        if not self.magnet_cli.service_is_ready():
            self.get_logger().error('/magnet service not ready!')
            return
        req = SetBool.Request()
        req.data = on
        future = self.magnet_cli.call_async(req)
        future.add_done_callback(lambda f, on=on: self._cb_magnet_done(f, on))
        self.get_logger().info(f'magnet -> {"ON" if on else "OFF"}')

    def _cb_magnet_done(self, future, on):
        try:
            res = future.result()
            self.get_logger().info(f'[magnet {"on" if on else "off"}] success={res.success} | {res.message}')
        except Exception as e:
            self.get_logger().warn(f'[magnet] exception: {e}')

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
            if res.success:
                self.unlock_ok = True
        except Exception as e:
            self.get_logger().warn(f'[unlock] exception: {e}')
        self.unlock_pending = False


    # ==================================================================
    # COMMAND PUBLISHING
    # ==================================================================

    def publish_zero(self):
        self.publish_joint_velocities([0.0] * 6)

    def publish_joint_velocities(self, vel):
        # last line of defence: no joint over JOINT_MAX_EACH (a message over 0.60 rad/s on ANY joint is dropped whole)
        m = max(abs(v) for v in vel) if vel else 0.0
        if m > JOINT_MAX_EACH:
            vel = [v * JOINT_MAX_EACH / m for v in vel]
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
        dpos = math.dist(self.tcp_pos, self.win_pos)
        self.last_tcp_speed = dpos / dt
        if self.last_tcp_speed > TCP_SPEED_GUARD:
            self.speed_scale = max(0.3, self.speed_scale * 0.7)
            self.get_logger().warn(
                f'TCP speed {self.last_tcp_speed:.3f} m/s too high, speed_scale -> {self.speed_scale:.2f}')
        elif self.last_tcp_speed < 0.7 * TCP_SPEED_TARGET and self.speed_scale < 1.0:
            self.speed_scale = min(1.0, self.speed_scale * 1.1)
        self.win_t, self.win_pos = now, self.tcp_pos


    # ==================================================================
    # ORE / LEG SEQUENCING
    # ==================================================================

    def _begin_leg(self):
        self.path_idx    = 0
        self.prev_d_end  = None
        self.stuck_ticks = 0
        self.trim_count  = 0
        self.win_t       = None
        self.leg_base    = self.force_mean(30)
        if self.leg_i < len(self.legs):
            self.get_logger().info(
                f"=== leg {self.leg_i+1}/{len(self.legs)}: {self.legs[self.leg_i]['name']} ===")

    def _next_leg(self):
        self.leg_i += 1
        self._begin_leg()

    def _install_legs(self, legs):
        self.legs  = legs
        self.leg_i = 0
        self._begin_leg()

    def _plan_current(self, stage, offset=(0.0, 0.0)):
        """(Re)plan the current ore from where the arm is NOW. Returns True if there is a plan."""
        ore = self.ore_queue[self.ore_i]
        legs, ok, info = build_ore_legs(list(self.joint_angles), ore, stage, offset)
        for line in info:
            self.get_logger().info(line)
        if not ok or not legs:
            self.get_logger().error(f"Cannot plan {ore['name']} ({stage}); skipping it.")
            return False
        self._install_legs(legs)
        return True

    def _rescan_new_ores(self):
        """Add ores that perception has named since the last look (the arm may have hidden them)."""
        have = {o['name'] for o in self.ore_queue}
        for t in ore_types:
            for i in ore_ids:
                n = f'{t}_{i}'
                if n in have:
                    continue
                pos = self._lookup_ore(n)
                if pos is None:
                    continue
                self.ore_queue.append({'name': n, 'type': t, 'pos': pos, 'drop': CONTAINER_DROP[t]})
                self.get_logger().info(
                    f'late ore {n}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) -> drop {CONTAINER_DROP[t]}')

    # ---------------- ore package (Task 3A) ----------------

    def _is_package(self):
        return (self.ore_i < len(self.ore_queue)
                and self.ore_queue[self.ore_i]['type'] == PACKAGE_KIND)

    def _n_ores(self):
        return sum(1 for o in self.ore_queue if o['type'] != PACKAGE_KIND)

    def _held_band(self):
        if self._is_package():
            return PKG_HELD_MIN_N, PKG_HELD_MAX_N
        return HELD_MIN_N, HELD_MAX_N

    def _offsets(self):
        return PKG_PICK_OFFSETS if self._is_package() else PICK_OFFSETS

    def _publish_lifted(self):
        if self.pkg_lifted_sent:
            return
        self.pkg_lifted_sent = True
        self.lifted_pub.publish(Bool(data=True))
        self.get_logger().info('##### Package held clear of the deck: told the eBot it may go home #####')

    def _signal_near_done(self):
        '''Tell the planner the arm has started its last ore, so the eBot can set off with the package.'''
        if self.near_done_sent:
            return
        self.near_done_sent = True
        self.near_done_pub.publish(Bool(data=True))
        self.get_logger().info('##### Told the eBot to bring the package #####')

    def _try_queue_package(self):
        '''
        Called only once every ore is done: if the eBot is beside the arm and perception publishes
        the package, queue it as the last job. Returns True when it was queued.
        '''
        if self.pkg_state != 'waiting' or not self.ebot_at_arm:
            return False
        pos = self._lookup_ore(PACKAGE_FRAME)
        if pos is None:
            now = time.monotonic()
            if now - self.pkg_last_log > 5.0:
                self.pkg_last_log = now
                self.get_logger().info(f'eBot is beside the arm; waiting for the {PACKAGE_FRAME} transform.')
            return False
        r = math.hypot(pos[0], pos[1])
        if not (PKG_REACH_R[0] <= r <= PKG_REACH_R[1]):
            self.get_logger().error(
                f'{PACKAGE_FRAME} at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) is {r:.2f} m from the base '
                f'axis, outside {PKG_REACH_R}: not picking it (check the eBot stop pose).')
            self.pkg_state = 'failed'
            return False
        self.ore_queue.insert(self.ore_i, {'name': PACKAGE_FRAME, 'type': PACKAGE_KIND,
                                           'pos': pos, 'drop': CRUSHER_DROP})
        self.pkg_state = 'queued'
        self.get_logger().info(
            f'##### eBot beside the arm, now the package: {PACKAGE_FRAME} at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) '
            f'-> crusher {CRUSHER_DROP} #####')
        return True

    def _start_next_ore(self):
        self._rescan_new_ores()
        if PACKAGE_WHEN_READY:
            self._try_queue_package()           # safe point between two pick-and-place cycles
        if self.ore_i >= len(self.ore_queue) and self._n_ores() < EXPECTED_ORES:
            if self.final_wait_t0 is None:
                self.final_wait_t0 = time.monotonic()
                self.get_logger().warn(f'Only {self._n_ores()} of {EXPECTED_ORES} ores sorted so far: '
                                       f'waiting up to {FINAL_WAIT_S:.0f} s for the camera to name the rest.')
            if time.monotonic() - self.final_wait_t0 < FINAL_WAIT_S:
                self.publish_zero()
                return
        if self.ore_i >= len(self.ore_queue) and self.given_up and self.retry_pass < 2:
            # second chance for every ore that was skipped or given up: take its CURRENT position
            self.retry_pass += 1
            names, self.given_up = self.given_up, []
            for n in names:
                pos = self._lookup_ore(n)
                if pos is None:
                    continue
                kind = n.rsplit('_', 1)[0]
                self.ore_queue.append({'name': n, 'type': kind, 'pos': pos, 'drop': CONTAINER_DROP[kind]})
                self.get_logger().warn(f'Trying {n} again (pass {self.retry_pass}) at '
                                       f'({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})')
        if self.ore_i >= len(self.ore_queue) and self.pkg_state == 'waiting':
            self._signal_near_done()                # (no-op if already sent: covers fewer than four ores found)
            # ALL FOUR ORES ARE DONE: only now the package is picked (the eBot waits beside the arm
            # until then). If it is not there yet, hold still and wait for it.
            if self._try_queue_package():
                self.pkg_wait_t0 = None
            elif self.pkg_wait_t0 is None:
                self.pkg_wait_t0 = time.monotonic()
                self.get_logger().info('All ores done: waiting for the ore package on the eBot.')
            if self.pkg_state == 'waiting':
                if time.monotonic() - self.pkg_wait_t0 < PACKAGE_WAIT_S:
                    self.publish_zero()
                    return
                self.get_logger().error(f'No package after {PACKAGE_WAIT_S:.0f} s: going home without it.')
                self.pkg_state = 'failed'
        if self.ore_i >= len(self.ore_queue) and not self.homed and self.home_q is not None:
            self.homed = True
            legs, ok, info = build_home_legs(list(self.joint_angles), self.home_q)
            for line in info:
                self.get_logger().warn(line)
            if ok and legs:
                self.get_logger().info('##### All ores done: returning to the start pose #####')
                self.stage = 'home'
                self._install_legs(legs)
                return
        if self.ore_i >= len(self.ore_queue):
            self.publish_zero()
            self.finished = True
            self.get_logger().info(
                f'=== DONE: picked {self.n_picked}, dropped {self.n_dropped} item(s) '
                f'({self._n_ores()} ores + package {self.pkg_state}), '
                f'{self.total_stops} protective stop(s). ===')
            return
        ore = self.ore_queue[self.ore_i]
        if ore['type'] != PACKAGE_KIND:
            self.ores_started += 1
            if self.ores_started >= EXPECTED_ORES or self.ore_i == len(self.ore_queue) - 1:
                self._signal_near_done()
        self.stage      = 'pick'
        self.ore_stops  = 0
        self.pick_try   = 0
        self.act_state  = None
        self.get_logger().info(
            f"##### ORE {self.ore_i+1}/{len(self.ore_queue)}: {ore['name']} "
            f"at ({ore['pos'][0]:.3f}, {ore['pos'][1]:.3f}, {ore['pos'][2]:.3f}) #####")
        if not self._plan_current('pick', self._offsets()[0]):
            self._finish_ore(False)

    def _finish_ore(self, success):
        ore = self.ore_queue[self.ore_i]
        self.get_logger().info(f"--- {ore['name']}: {'SORTED' if success else 'GIVEN UP'} ---")
        if ore['type'] == PACKAGE_KIND:
            if success:
                self.pkg_state = 'done'
                self._publish_lifted()               # in case the hover check was skipped
            elif self.pkg_lifted_sent:
                self.pkg_state = 'failed'            # it left the deck and was lost: nothing to retry
            else:
                self.pkg_attempts += 1
                self.pkg_state = 'waiting' if self.pkg_attempts < PKG_MAX_ATTEMPTS else 'failed'
                self.get_logger().warn(f'Package attempt {self.pkg_attempts}/{PKG_MAX_ATTEMPTS} failed '
                                       f'({"will retry" if self.pkg_state == "waiting" else "giving up"}).')
        elif not success and ore['name'] not in self.given_up:
            self.given_up.append(ore['name'])
        self.ore_i     += 1
        self.legs       = []
        self.leg_i      = 0
        self.act_state  = None
        self.lost_since = None

    def _begin_capture(self):
        """The tool is on the ore: stand still, coil on."""
        self.publish_zero()
        self.act_state = 'capture'
        self.act_t0 = self.get_clock().now()
        self._set_magnet(True)
        self.get_logger().info(
            f"Magnet on at ({self.tcp_pos[0]:.3f}, {self.tcp_pos[1]:.3f}, {self.tcp_pos[2]:.3f}); "
            f"force +{self.force_mean(5) - self.leg_base:.2f} N over the pre-descent level.")

    def _begin_release(self):
        self.publish_zero()
        self.act_state = 'release'
        self.act_t0 = self.get_clock().now()
        self._set_magnet(False)

    def _begin_check(self, which):
        self.publish_zero()
        self.check_kind = which
        self.act_state = 'check'
        self.act_t0 = self.get_clock().now()

    def _run_action(self):
        """capture / held-check / release. The arm stands still while it runs."""
        self.publish_zero()
        elapsed = (self.get_clock().now() - self.act_t0).nanoseconds / 1e9

        if self.act_state == 'capture':
            if elapsed >= CAPTURE_DWELL_S:
                self.act_state = None
                self._next_leg()                    # -> lift 8 cm (held check at its end)

        elif self.act_state == 'check':
            if elapsed < CHECK_SETTLE_S:
                return
            f = self.force_mean(CHECK_WINDOW)
            lo, hi = self._held_band()
            what = 'Package' if self._is_package() else 'Ore'
            if lo <= f <= hi:
                self.get_logger().info(f'{what} HELD at the {self.check_kind} check (force {f:.2f} N, '
                                       f'band {lo}-{hi}). Carrying on.')
                if self.check_kind == 'lift':
                    self.stage = 'carry'
                    self.n_picked += 1
                if self.check_kind == 'hover' and self._is_package():
                    self._publish_lifted()
                self.act_state = None
                self._next_leg()
                return
            if self.check_kind == 'hover':
                self.stage = 'pick'                 # it fell off on the way up
                self.n_picked = max(0, self.n_picked - 1)
            self.get_logger().warn(f'NOT held at the {self.check_kind} check (force {f:.2f} N). Releasing the coil.')
            self._set_magnet(False)
            self.act_state = None
            self.pick_try += 1
            offsets = self._offsets()
            if self.pick_try < len(offsets):
                off = offsets[self.pick_try]
                self.get_logger().warn(f'Retry {self.pick_try}/{len(offsets)-1} with offset '
                                       f'({off[0]*1000:.0f}, {off[1]*1000:.0f}) mm.')
                if not self._plan_current('pick', off):
                    self._finish_ore(False)
            else:
                self.get_logger().error('Pick failed after all retries; giving this ore up.')
                self._finish_ore(False)

        elif self.act_state == 'release':
            if elapsed >= DROP_SETTLE_S:
                self.get_logger().info(f'Released; force now {self.force_mean(10):.2f} N.')
                self.stage = 'dropped'
                self.n_dropped += 1
                if not self._is_package():
                    self.ores_dropped += 1
                    if self.ores_dropped >= RELEASE_AFTER_DROPS:
                        self._signal_near_done()    # first ore is in its container: the eBot sets off now
                self.act_state = None
                self._next_leg()

    # ---------------- protective stop handling ----------------

    def _begin_retreat(self):
        """Unlocked: leave the fault at once (the recovery window is 5 s of commanding)."""
        q = list(self.joint_angles)
        S0 = q[1] + q[2] + q[3]
        S = tool_down_S(S0)
        cur = fk_pos(q)
        path, ok, name, speed = None, False, '', RETREAT_SPEED
        if self.stop_code == CODE_COLLISION and abs(S0 - S) < 0.1:
            up = (cur[0], cur[1], cur[2] + RETREAT_UP)
            path, _, ok = cartesian_line(cur, up, q[:3], S)
            name = 'retreat up (contact)'
        if not ok or not path:
            path, ok = unfold_path(q, S)
            name, speed = 'retreat to the unfolded pose', TCP_SPEED_TARGET
        self.stop_phase = None
        self.recovering = True
        self._install_legs([{'name': name, 'path': path, 'kind': 'settle', 'speed': speed,
                             'check_held': False}])

    def _recover_replan(self):
        """The retreat is done: re-plan the current ore from where the arm is, or give it up."""
        self.publish_zero()
        self.act_state = None
        self.recovering = False
        if self.ore_i >= len(self.ore_queue):
            return
        ore = self.ore_queue[self.ore_i]
        if self.ore_stops > MAX_STOPS_PER_ORE:
            self.get_logger().error(f'{self.ore_stops} protective stops on {ore["name"]}: giving it up.')
            if self.stage == 'carry':
                self._set_magnet(False)
            self._finish_ore(False)
            return
        if self.stage == 'dropped':
            self._finish_ore(True)
            return
        self.get_logger().warn(f'Re-planning {ore["name"]} from the current pose '
                               f'(stage {self.stage}, stop {self.ore_stops}/{MAX_STOPS_PER_ORE}).')
        offsets = self._offsets()
        off = offsets[min(self.pick_try, len(offsets) - 1)]
        if not self._plan_current(self.stage, off):
            if self.stage == 'carry':
                self._set_magnet(False)
            self._finish_ore(False)


    # ==================================================================
    # MAIN CONTROL LOOP
    # ==================================================================

    def process_ores(self):

        if self.tcp_pos is None or self.joint_angles is None or self.arm_status is None:
            return
        if self.finished:
            self.publish_zero()
            return

        self.tick += 1
        now = self.get_clock().now()
        code = self.arm_status

        # ---------------- protective stop: count, unlock, retreat, re-plan ----------------
        crit = code in PROTECTIVE_CODES
        if crit and self.prev_status not in PROTECTIVE_CODES:
            self.total_stops += 1
            self.ore_stops += 1
            self.stop_code = code
            self.stop_phase = 'unlock'
            self.unlock_ok = False
            self.legs, self.leg_i, self.act_state, self.recovering = [], 0, None, False
            self.get_logger().error(
                f'PROTECTIVE STOP (status {code}) #{self.total_stops}: {self.last_reason or "no detail"}')
        self.prev_status = code
        t_s = now.nanoseconds / 1e9
        if crit:
            if self.crit_since is None:
                self.crit_since = t_s
        else:
            self.crit_since = None

        if self.stop_phase == 'unlock':
            self.publish_zero()
            if self.unlock_ok:
                self._begin_retreat()
            else:
                self._request_unlock(f'status {code}')
            return
        if self.recovering and crit and self.crit_since is not None and t_s - self.crit_since > RELATCH_S:
            # still (or again) critical after the unlock: unlock once more, without counting it as a new stop
            self.stop_phase, self.unlock_ok, self.crit_since = 'unlock', False, None
            self.legs, self.leg_i = [], 0
            return

        # ---------------- coil / held-check / release in progress ----------------
        if self.act_state is not None:
            self._run_action()
            return

        # ---------------- need a plan? ----------------
        if not self.legs or self.leg_i >= len(self.legs):
            if self.recovering:
                self._recover_replan()
                return
            if self.legs and self.leg_i >= len(self.legs):
                if self.stage == 'home':
                    self.legs, self.leg_i = [], 0
                else:
                    self._finish_ore(self.stage == 'dropped')
            self._start_next_ore()
            return

        leg   = self.legs[self.leg_i]
        kind  = leg['kind']
        q     = self.joint_angles
        path  = leg['path']
        stop_on_target = kind in ('settle', 'guard', 'drop')
        vel, self.path_idx, d_end, s_cmd, gain = path_follow(
            q, path, self.path_idx, stop_on_target, leg['speed'], self.speed_scale)

        # ---------------- guarded descent: stop on contact ----------------
        if kind == 'guard':
            rise = self.force_mean(10) - self.leg_base
            if rise > CONTACT_N or self.arm_status == WARNING_COLLISION:
                self.get_logger().info(
                    f'Contact: force +{rise:.2f} N, status {self.arm_status}, tcp z {self.tcp_pos[2]:.3f} m.')
                self._begin_capture()
                return
            if d_end <= JOINT_TOL:
                self.get_logger().warn('Reached the deepest point without contact; energising anyway.')
                self._begin_capture()
                return

        # ---------------- arrival ----------------
        elif kind == 'move':
            if d_end <= LEG_END_TOL:
                self._next_leg()
                return
        else:                                   # 'settle' | 'drop'
            if d_end <= (DROP_TOL if kind == 'drop' else SETTLE_TOL):
                self.publish_zero()
                if kind == 'drop':
                    tcp_dist = math.dist(fk_pos(path[-1]), self.tcp_pos)
                    if tcp_dist > DROP_POS_TOL and self.trim_count < MAX_TRIMS:
                        # model vs real TCP: shift the last point so the real TCP lands on the target
                        model = fk_pos(q)
                        corr = [self.tcp_pos[i] - model[i] for i in range(3)]
                        tgt = fk_pos(path[-1])
                        adj = [tgt[i] - corr[i] for i in range(3)]
                        x, ok = solve_ik(adj, path[-1][:3], tool_down_S(sum(q[1:4])))
                        if ok:
                            path[-1] = arm_q(x[0], x[1], x[2], tool_down_S(sum(q[1:4])))
                        self.trim_count += 1
                        self.get_logger().warn(f'drop: {tcp_dist*1000:.1f} mm off, trim {self.trim_count}/{MAX_TRIMS}.')
                        return
                    self._begin_release()
                elif leg['check_held']:
                    self._begin_check(leg['check_held'])
                else:
                    self._next_leg()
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

        if self.tick % 40 == 0:
            self.get_logger().info(
                f"[{leg['name']}] err={d_end:.3f} rad | cmd={s_cmd:.3f} rad/s | "
                f"tcp_v={self.last_tcp_speed:.3f} m/s | F={self.force if self.force is not None else float('nan'):.2f} N | "
                f"pos=[{self.tcp_pos[0]:.3f}, {self.tcp_pos[1]:.3f}, {self.tcp_pos[2]:.3f}]")


##################### MAIN FUNCTION #######################

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ore_sorter()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node is not None:
                node.publish_zero()
        except Exception:
            pass
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()