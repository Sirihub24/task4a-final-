#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          1877
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    task3B_planning.py
# Functions:
#			        wrap_angle, yaw_to_quaternion, inflate_mask, astar_search, segment_free,
#                   string_pull, tighten_path, round_corners, resample_path, GridMap.to_cell, GridMap.to_world,
#                   ebot_planner.mapcb, ebot_planner.odomcb, ebot_planner.plan_path,
#                   ebot_planner.publish_path, ebot_planner.request_ore_package,
#                   ebot_planner.packageliftedcb, ebot_planner.announce_at_arm,
#                   ebot_planner.process_planning, main
# Nodes:		    Publishing Topics  - [ /ebot_path, /ebot_at_arm ]
#                   Subscribing Topics - [ /map, /odom, /package_lifted ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import heapq
from collections import deque
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_srvs.srv import Trigger
from std_msgs.msg import Bool


##################### TASK CONSTANTS #######################

# The map is published ONCE, as the world loads, and held for late subscribers.
map_topic = '/map'

# Your follower reads the path from here, with the same held-message QoS.
path_topic = '/ebot_path'

odom_topic = '/odom'
spawn_service = '/spawn_ore_package'

# Every pose in the path, and the path itself, is in this frame.
map_frame = 'map'

# Handover with the arm (topics of our own, latched Bool)
ebot_at_arm_topic = '/ebot_at_arm'          # we publish True once the eBot stands still at the stop pose
package_lifted_topic = '/package_lifted'    # the arm publishes True once the package is off the deck
arm_near_done_topic = '/arm_near_done'      # the arm publishes True once it starts its LAST ore

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
# map == world in x / y (the eBot manual). The arm's base_link is at world (-0.597, 1.865), so the
# stop pose (0.0, 1.9) puts the eBot - and the package on its deck - about 0.6 m in front of the arm,
# inside its reach and in the camera's view. Either yaw, 0.0 or 3.14, is accepted there.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
arm_pose = (0.0, 1.9, 0.0)                  # Task 3A stop pose beside the arm

# The lap, as (start, end) of each step, in the order they are driven.
steps = [
    (home_pose, ore_drop_pose),     # step 1: then request the ore package
    (ore_drop_pose, arm_pose),      # step 2: then tell the arm, and wait until it has lifted the package
    (arm_pose, home_pose),          # step 3: only after /package_lifted
]
ARM_STEP = 1                        # index of the step that ends beside the arm
HOME_STEP = 2                       # index of the step that may start only once the package is lifted

# ---- Planner tuning (our own constants) ----
occupied_threshold = 50             # occupancy value counted as a rock
# Keep-out radius round every occupied cell, tried in this order. The first radius that
# still gives a path is used: a big radius keeps the chassis off the rocks, a smaller one
# is only a fallback for a crowded layout. THIS IS THE KNOB for the "room vs length" trade.
# 3B: the map may miss rocks, so start with more clearance and keep the floor at 0.31 m
inflation_ladder_m = (0.45, 0.42, 0.40, 0.37, 0.34, 0.31)
min_keepout_m = 0.31                # smallest keep-out radius plan_path may use (coarse cells only make rocks bigger: never less clearance than this)
min_gain_m = 0.15                  # a smaller radius must save at least this much path to be chosen
pose_clear_m = 0.30                 # keep-out is lifted this far round a step's start and end
corner_slack_m = 0.08               # a rounded corner may come this much closer than the radius
corner_max_cut_m = 0.50             # largest piece of a straight leg used up by one rounded corner
path_spacing_m = 0.10               # distance between published points
plan_resolution_m = 0.05            # the map is planned on cells this size (the 3B map is 5 mm/cell: 2.5 M cells
                                    # made each A* take 10-27 s). A coarse cell is a rock if ANY fine cell in it is,
                                    # so no rock is ever lost; rocks can only grow, by less than one coarse cell.

valid_yaws = (0.0, math.pi)         # both count at the ore drop pose and the arm pose

# ---- Step bookkeeping ----
arm_release_delay_s = 0.0           # extra wait after the arm starts its last ore, before the eBot sets off (TUNE)
arm_wait_max_s = 90.0               # never wait longer than this for the arm: set off anyway
still_lin_mps = 0.05                # "standing still": below this linear speed ...
still_ang_rps = 0.05                # ... and below this turn rate
still_hold_s = 0.5                  # ... for this long
still_window_s = 1.0                # or: the mean pose of the last half of this window ...
still_win_pos_m = 0.015             # ... is this close to the mean pose of the half before
still_win_yaw_rad = 0.03            # ... (and this close in yaw): averaging beats the odometry noise
end_pos_tol_m = 0.3                 # step done: within this of the end pose (task page)
end_yaw_tol_rad = 0.15              # step done: within this of the end yaw (task page)
replan_retry_s = 1.0                # wait between planning attempts that found nothing
ore_settle_s = 0.6                  # let the package settle on the deck before moving off
ore_retry_s = 1.0                   # wait between ore package requests
ore_max_tries = 6

neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1),
              (-1, -1), (-1, 1), (1, -1), (1, 1)]


##################### HELPER FUNCTIONS #######################

def wrap_angle(angle):
    '''Wrap an angle to [-pi, pi].'''
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quaternion(yaw):
    '''Return (z, w) of a rotation about the vertical axis.'''
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class GridMap:
    '''
    Description:    The occupancy grid's geometry, and the conversion between map
                    coordinates and (row, col) cells in both directions.
    '''

    def __init__(self, origin_x, origin_y, resolution, width, height):
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.resolution = resolution
        self.width = width
        self.height = height

    def to_cell(self, x, y):
        '''Map (x, y) -> (row, col); None if outside the grid.'''
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        if 0 <= row < self.height and 0 <= col < self.width:
            return (row, col)
        return None

    def to_world(self, cell):
        '''(row, col) -> map coordinates of the cell centre.'''
        return (self.origin_x + (cell[1] + 0.5) * self.resolution,
                self.origin_y + (cell[0] + 0.5) * self.resolution)


def inflate_mask(occupied, radius_cells):
    '''
    Description:    Grow every occupied cell by radius_cells (disc shaped).

    Args:
        occupied (ndarray):     Boolean grid, True where there is a rock
        radius_cells (float):   Inflation radius in cells

    Returns:
        ndarray:    Boolean grid of cells the eBot centre must not enter
    '''
    radius = int(math.ceil(radius_cells))
    height, width = occupied.shape
    inflated = occupied.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius_cells * radius_cells:
                continue
            dst = (slice(max(dy, 0), height + min(dy, 0)),
                   slice(max(dx, 0), width + min(dx, 0)))
            src = (slice(max(-dy, 0), height + min(-dy, 0)),
                   slice(max(-dx, 0), width + min(-dx, 0)))
            inflated[dst] |= occupied[src]
    return inflated


def astar_search(blocked, start, goal):
    '''
    Description:    8-connected A* over a boolean grid (written for this task, no planning package).
                    Diagonal moves may not squeeze between two blocked cells.

    Args:
        blocked (ndarray):  True where the eBot centre may not go
        start (tuple):      (row, col)
        goal (tuple):       (row, col)

    Returns:
        list:   [(row, col), ...] from start to goal, or None if there is no route
    '''
    height, width = blocked.shape
    rows = blocked.tolist()
    sqrt2 = math.sqrt(2.0)
    goal_row, goal_col = goal

    def heuristic(row, col):
        d_row = abs(row - goal_row)
        d_col = abs(col - goal_col)
        return (d_row + d_col) + (sqrt2 - 2.0) * min(d_row, d_col)      # octile distance

    open_heap = [(heuristic(*start), 0.0, start)]
    best = {start: 0.0}
    parent = {}
    closed = set()
    found = False
    while open_heap:
        _, cost, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            found = True
            break
        row, col = current
        for d_row, d_col in neighbours:
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < height and 0 <= n_col < width):
                continue
            if rows[n_row][n_col]:
                continue
            if d_row and d_col and (rows[row + d_row][col] or rows[row][col + d_col]):
                continue
            new_cost = cost + (sqrt2 if (d_row and d_col) else 1.0)
            nxt = (n_row, n_col)
            if new_cost < best.get(nxt, float('inf')):
                best[nxt] = new_cost
                parent[nxt] = current
                heapq.heappush(open_heap, (new_cost + heuristic(n_row, n_col), new_cost, nxt))
    if not found:
        return None

    cells = [goal]
    while cells[-1] != start:
        cells.append(parent[cells[-1]])
    cells.reverse()
    return cells


def segment_free(grid_map, blocked, p, q):
    '''True when the straight line p -> q only crosses free cells of 'blocked'.'''
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    samples = max(2, int(length / (grid_map.resolution * 0.4)) + 1)
    for i in range(samples + 1):
        t = i / samples
        cell = grid_map.to_cell(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        if cell is None or blocked[cell]:
            return False
    return True


def string_pull(grid_map, blocked, points):
    '''Drop every point that the straight line between its neighbours can skip over.'''
    out = [points[0]]
    i = 0
    last = len(points) - 1
    while i < last:
        j = last
        while j > i + 1 and not segment_free(grid_map, blocked, points[i], points[j]):
            j -= 1
        out.append(points[j])
        i = j
    return out


def tighten_path(grid_map, blocked, vertices, passes=8):
    '''
    Description:    Pull every interior corner of a polyline towards the straight line between its
                    two neighbours, as far as the new legs still cross only free cells of 'blocked'.
                    A* vertices sit on cell centres, a little short of the true tight corner; this
                    removes that slack. The keep-out mask is the same one the path was planned on.
    '''
    pts = list(vertices)
    if len(pts) < 3:
        return pts
    for _ in range(passes):
        moved = False
        for k in range(1, len(pts) - 1):
            a, v, b = pts[k - 1], pts[k], pts[k + 1]
            abx, aby = b[0] - a[0], b[1] - a[1]
            denom = abx * abx + aby * aby
            if denom < 1e-12:
                continue
            t = max(0.0, min(1.0, ((v[0] - a[0]) * abx + (v[1] - a[1]) * aby) / denom))
            tgt = (a[0] + t * abx, a[1] + t * aby)
            old_len = math.hypot(v[0] - a[0], v[1] - a[1]) + math.hypot(b[0] - v[0], b[1] - v[1])
            for f in (1.0, 0.75, 0.5, 0.35, 0.2, 0.1, 0.05):
                cand = (v[0] + f * (tgt[0] - v[0]), v[1] + f * (tgt[1] - v[1]))
                new_len = math.hypot(cand[0] - a[0], cand[1] - a[1]) + math.hypot(b[0] - cand[0], b[1] - cand[1])
                if old_len - new_len < 1e-4:
                    continue
                if segment_free(grid_map, blocked, a, cand) and segment_free(grid_map, blocked, cand, b):
                    pts[k] = cand
                    moved = True
                    break
        if not moved:
            break
    return pts


def round_corners(grid_map, check, vertices):
    '''
    Description:    Replace each sharp corner of a polyline by a short curve (quadratic Bezier),
                    as long as the curve stays on free cells of 'check'. A corner whose curve
                    would not fit is left sharp.
    '''
    if len(vertices) < 3:
        return list(vertices)
    out = [vertices[0]]
    for k in range(1, len(vertices) - 1):
        a, v, b = vertices[k - 1], vertices[k], vertices[k + 1]
        l_in = math.hypot(a[0] - v[0], a[1] - v[1])
        l_out = math.hypot(b[0] - v[0], b[1] - v[1])
        cut = min(corner_max_cut_m, 0.45 * l_in, 0.45 * l_out)
        curve = None
        while cut > 0.03:
            p_in = (v[0] + (a[0] - v[0]) / l_in * cut, v[1] + (a[1] - v[1]) / l_in * cut)
            p_out = (v[0] + (b[0] - v[0]) / l_out * cut, v[1] + (b[1] - v[1]) / l_out * cut)
            steps_n = 10
            candidate = []
            for s in range(steps_n + 1):
                t = s / steps_n
                candidate.append(((1 - t) ** 2 * p_in[0] + 2 * (1 - t) * t * v[0] + t * t * p_out[0],
                                  (1 - t) ** 2 * p_in[1] + 2 * (1 - t) * t * v[1] + t * t * p_out[1]))
            ok = all(segment_free(grid_map, check, candidate[s], candidate[s + 1])
                     for s in range(steps_n))
            if ok:
                curve = candidate
                break
            cut *= 0.6
        if curve is None:
            out.append(v)
        else:
            out.extend(curve)
    out.append(vertices[-1])
    return out


def resample_path(points, spacing):
    '''Walk along a polyline and drop a point every 'spacing' metres; the last point stays exact.'''
    out = [points[0]]
    carry = 0.0
    for i in range(len(points) - 1):
        p, q = points[i], points[i + 1]
        seg = math.hypot(q[0] - p[0], q[1] - p[1])
        if seg < 1e-9:
            continue
        pos = spacing - carry
        while pos < seg:
            t = pos / seg
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            pos += spacing
        carry = seg - (pos - spacing)
    if math.hypot(out[-1][0] - points[-1][0], out[-1][1] - points[-1][1]) < 0.3 * spacing and len(out) > 1:
        out.pop()                                           # avoid a tiny last hop
    out.append(points[-1])
    return out


def path_length(points):
    '''Length of a polyline in metres.'''
    return sum(math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
               for i in range(len(points) - 1))


##################### CLASS DEFINITION #######################

class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to read the map, plan a path for each
                    step of the lap, publish it on /ebot_path, and request the ore package
                    at the end of step 1.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # A held message: kept by the publisher and handed to anyone who subscribes later.
        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)                # your follower drives what you publish here
        self.at_arm_pub = self.create_publisher(Bool, ebot_at_arm_topic, latched)       # handover: the eBot is beside the arm
        self.lifted_sub = self.create_subscription(Bool, package_lifted_topic, self.packageliftedcb, latched)
        self.near_done_sub = self.create_subscription(Bool, arm_near_done_topic, self.armneardonecb, latched)

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)                  # drops the ore package onto the eBot

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1                                                                 # rate of time to run one planning cycle (seconds)
        self.timer = self.create_timer(plan_rate, self.process_planning)                # creating a timer based function which gets called on every 0.1 seconds (as defined by 'plan_rate' variable)

        self.grid = None                                                                # the map (from mapcb())
        self.odom = None                                                                # where the base is (from odomcb())
        self.step = 0                                                                   # which step of the lap is next (index into 'steps')

        ############ ADD YOUR CODE HERE ############

        # Map: geometry, the raw rock cells and the inflated masks already built
        self.grid_map = None
        self.occupied = None
        self.inflated_cache = {}

        # Base pose and speed (from odom)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.lin_speed = 0.0
        self.ang_speed = 0.0
        self.pose_hist = deque()                    # (t, x, y, yaw) of the last two seconds

        # Where the current step stands
        self.path_published = False                 # the current step's path has gone out
        self.end_yaws = [0.0]                       # yaws that finish the current step
        self.still_since = None                     # when the eBot last came to rest
        self.next_plan_time = 0.0                   # earliest time for the next planning attempt
        self.last_warn_time = -1e9

        # Ore package request
        self.ore_pending = False                    # a request is in flight
        self.ore_done = False                       # the package has landed
        self.ore_done_at = 0.0
        self.ore_tries = 0
        self.ore_next_try = 0.0

        # Handover with the arm
        self.package_lifted = False                 # the arm has the package clear of the deck
        self.at_arm_announced = False
        self.last_wait_log = -1e9
        self.arm_near_done = False                  # the arm has started its last ore
        self.arm_near_done_t = 0.0
        self.arm_wait_t0 = None                     # when the eBot began waiting at the ore drop pose

        self.preplanned = None                      # (step, map version, points): next step planned in advance
        self.map_version = 0

        self.finished = False
        self.last_now = 0.0                         # 3B: sim clock last seen (a jump back = new run)

        ############################################


    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Use this function to receive the occupancy grid of the arena.

        Args:
            data (OccupancyGrid):    The arena, one value per cell

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        info = data.info
        cells = np.array(data.data, dtype=np.int16).reshape(info.height, info.width)    # row * width + col
        fine = cells >= occupied_threshold
        unknown = cells < 0                                        # 3B: unknown cells are not safe either
        if unknown.mean() < 0.30:                                  # (only if the grid is mostly known)
            fine = fine | unknown
        # plan on a coarse grid: a coarse cell is blocked if any of its fine cells is (max-pooling)
        k = max(1, int(round(plan_resolution_m / info.resolution)))
        rows, cols = -(-info.height // k), -(-info.width // k)
        padded = np.zeros((rows * k, cols * k), dtype=bool)
        padded[:info.height, :info.width] = fine
        self.occupied = padded.reshape(rows, k, cols, k).any(axis=(1, 3))
        self.grid_map = GridMap(info.origin.position.x, info.origin.position.y,
                                info.resolution * k, cols, rows)
        self.inflated_cache = {}
        self.map_version += 1
        self.preplanned = None
        self.grid = data
        self.get_logger().info(
            f'Map received: {info.width}x{info.height} cells at {info.resolution} m/cell, '
            f'origin ({info.origin.position.x:.2f}, {info.origin.position.y:.2f}), '
            f'{int(self.occupied.sum())} occupied cells after planning at {self.grid_map.resolution:.3f} m/cell')

        ############################################


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is.

        Args:
            data (Odometry):    Pose and velocity of the base

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        pose = data.pose.pose
        self.x = pose.position.x
        self.y = pose.position.y
        q = pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        twist = data.twist.twist
        # 3B: noisy twist -> low-pass filter, so "standing still" is not lost to a single spike
        self.lin_speed += 0.3 * (math.hypot(twist.linear.x, twist.linear.y) - self.lin_speed)
        self.ang_speed += 0.3 * (abs(twist.angular.z) - self.ang_speed)
        self.odom = data
        now = self.now_s()
        self.pose_hist.append((now, self.x, self.y, self.yaw))
        while self.pose_hist and (now - self.pose_hist[0][0] > 2.0 * still_window_s
                                  or now < self.pose_hist[0][0]):
            self.pose_hist.popleft()

        ############################################


    def armneardonecb(self, data):
        '''The arm reports it has started its last ore: the eBot may now bring the package.'''
        if data.data and not self.arm_near_done:
            self.arm_near_done = True
            self.arm_near_done_t = self.now_s()
            self.get_logger().info('Arm says go (first ore in its container): the eBot brings the package.')


    def packageliftedcb(self, data):
        '''
        Description:    The arm reports that the package is held clear of the eBot's deck.
        '''
        if data.data and not self.at_arm_announced:
            # 3B: /package_lifted is latched. A True that arrives before the eBot has even reached the arm
            # is a leftover from an earlier run, not this run's package: ignore it.
            self.get_logger().warn('Ignoring /package_lifted: the eBot has not reached the arm yet (stale latched message).')
            return
        if data.data and not self.package_lifted:
            self.get_logger().info('Arm confirms the package is lifted: the eBot may go home.')
        self.package_lifted = self.package_lifted or bool(data.data)


    def announce_at_arm(self, at_arm):
        '''
        Description:    Tell the arm and perception whether the eBot stands at its stop pose.
        '''
        self.at_arm_pub.publish(Bool(data=bool(at_arm)))
        self.at_arm_announced = bool(at_arm)
        self.get_logger().info(f'{ebot_at_arm_topic} -> {bool(at_arm)}')


    def blocked_mask(self, radius_m, start, end):
        '''
        Description:    Costmap for one planning attempt: every rock grown by radius_m, except
                        round the step's start and end poses, which are kept free so a pose that
                        sits near a rock or a wall can still be left and reached.
        '''
        key = round(radius_m, 3)
        if key not in self.inflated_cache:
            self.inflated_cache[key] = inflate_mask(self.occupied, radius_m / self.grid_map.resolution)
        blocked = self.inflated_cache[key].copy()

        gm = self.grid_map
        rows = np.arange(gm.height)[:, None]
        cols = np.arange(gm.width)[None, :]
        for pose in (start, end):
            cell = gm.to_cell(pose[0], pose[1])
            if cell is None:
                continue
            clear = ((rows - cell[0]) ** 2 + (cols - cell[1]) ** 2) <= (pose_clear_m / gm.resolution) ** 2
            blocked[clear & ~self.occupied] = False                 # a real rock cell is never freed
        return blocked


    def plan_path(self, start, end):
        '''
        Description:    Plans a path from 'start' to 'end' that stays clear of every rock.

        Args:
            start (tuple):    (x, y, yaw) where the step begins, in the map frame
            end (tuple):      (x, y, yaw) where the step ends, in the map frame

        Returns:
            list:             [(x, y), ...] from 'start' to 'end', or None if no path was found
        '''

        points = None

        ############ ADD YOUR CODE HERE ############

        if self.grid_map is None:
            return None
        gm = self.grid_map
        start_cell = gm.to_cell(start[0], start[1])
        end_cell = gm.to_cell(end[0], end[1])
        if start_cell is None or end_cell is None:
            self.get_logger().error('A step pose lies outside the map.')
            return None

        # Compare valid routes instead of accepting the first route found.
        # A conservative minimum clearance is retained to avoid trading a tiny
        # score gain for a higher collision risk.
        best_points = None
        best_length = float('inf')
        best_radius = None

        for radius in inflation_ladder_m:
            if radius < min_keepout_m - 1e-9:
                continue

            blocked = self.blocked_mask(radius, start, end)
            cells = astar_search(blocked, start_cell, end_cell)
            if cells is None:
                self.get_logger().warn(f'No route with {radius:.2f} m keep-out, trying less.')
                continue

            raw = [gm.to_world(c) for c in cells]
            raw[0] = (start[0], start[1])
            raw[-1] = (end[0], end[1])

            corners = string_pull(gm, blocked, raw)
            corners = tighten_path(gm, blocked, corners)            # remove cell-centre slack, same keep-out
            corners = string_pull(gm, blocked, corners)
            slack = corner_slack_m if radius >= 0.38 else corner_slack_m / 2.0
            check = self.blocked_mask(max(radius - slack, 0.05), start, end)
            smooth = round_corners(gm, check, corners)
            candidate = resample_path(smooth, path_spacing_m)
            candidate_length = path_length(candidate)

            self.get_logger().info(
                f'Candidate {candidate_length:.3f} m with {radius:.2f} m keep-out.')

            if candidate_length < best_length - min_gain_m:
                best_points = candidate
                best_length = candidate_length
                best_radius = radius

        if best_points is not None:
            points = best_points
            self.get_logger().info(
                f'Selected {len(points)} points, {best_length:.3f} m, '
                f'keep-out {best_radius:.2f} m (straight line '
                f'{math.hypot(end[0] - start[0], end[1] - start[1]):.2f} m)')

        ############################################

        return points


    def pick_yaws(self, start, end, points):
        '''
        Description:    Chooses the yaw of the first and last pose of a path. At the ore drop pose
                        and the arm pose both 0.0 and 3.14 are valid, so take the one the eBot
                        already has (start) and the one it arrives with (end): less turning.

        Returns:
            (start_yaw, end_yaw, valid_end_yaws)
        '''
        def snap(yaw):
            return min(valid_yaws, key=lambda v: abs(wrap_angle(yaw - v)))

        start_free = start[:2] != home_pose[:2]
        end_free = end[:2] != home_pose[:2]

        start_yaw = snap(self.yaw) if start_free else start[2]

        if end_free:
            back = [p for p in points if math.hypot(p[0] - end[0], p[1] - end[1]) >= 0.3]
            ref = back[-1] if back else points[0]
            arrival = math.atan2(end[1] - ref[1], end[0] - ref[0])
            end_yaw = snap(arrival)
            return start_yaw, end_yaw, list(valid_yaws)
        return start_yaw, end[2], [end[2]]


    def publish_path(self, points, start, end):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.

        Args:
            points (list):    [(x, y), ...] as returned by plan_path()
            start (tuple):    (x, y, yaw) where the step begins
            end (tuple):      (x, y, yaw) where the step ends

        Returns:
        '''

        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        ############ ADD YOUR CODE HERE ############

        last = len(points) - 1
        for i, (x, y) in enumerate(points):
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path.header.stamp
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0

            if i == 0:
                yaw = start[2]
            elif i == last:
                yaw = end[2]
            else:                                                   # face along the path
                prev_pt, next_pt = points[i - 1], points[i + 1]
                yaw = math.atan2(next_pt[1] - prev_pt[1], next_pt[0] - prev_pt[0])
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z, pose.pose.orientation.w = yaw_to_quaternion(yaw)
            path.poses.append(pose)

        self.path_pub.publish(path)

        ############################################


    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package once the eBot stands still on the ore drop pose.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        now = self.now_s()
        if self.ore_done or self.ore_pending or now < self.ore_next_try:
            return

        if not self.spawn_client.service_is_ready():
            self.ore_next_try = now + 0.5
            return

        if self.ore_tries >= ore_max_tries:                         # do not hang the lap on it
            self.get_logger().error('Ore package request failed too many times, carrying on.')
            self.ore_done = True
            self.ore_done_at = now
            return

        self.ore_tries += 1
        self.ore_pending = True
        future = self.spawn_client.call_async(Trigger.Request())    # never wait for it in here
        future.add_done_callback(self.ore_reply)

        ############################################


    def ore_reply(self, future):
        '''Reply of /spawn_ore_package: remember whether the package landed.'''
        self.ore_pending = False
        now = self.now_s()
        try:
            reply = future.result()
        except Exception as err:
            self.get_logger().error(f'Ore package call failed: {err}')
            self.ore_next_try = now + ore_retry_s
            return
        self.get_logger().info(f'Ore package: success={reply.success} message="{reply.message}"')
        if reply.success:
            self.ore_done = True
            self.ore_done_at = now
        else:
            self.ore_next_try = now + ore_retry_s


    def now_s(self):
        '''Simulation time in seconds.'''
        return self.get_clock().now().nanoseconds * 1e-9


    def pose_window_still(self, now):
        '''
        True when the mean pose of the last half window matches the mean pose of the half before
        it. Averaging many samples cancels the odometry noise, and it does not use the twist.
        '''
        if not self.pose_hist or now - self.pose_hist[0][0] < still_window_s:
            return False
        half = still_window_s / 2.0
        new = [p for p in self.pose_hist if now - p[0] <= half]
        old = [p for p in self.pose_hist if half < now - p[0] <= still_window_s]
        if len(new) < 3 or len(old) < 3:
            return False

        def mean_pose(ps):
            mx = sum(p[1] for p in ps) / len(ps)
            my = sum(p[2] for p in ps) / len(ps)
            myaw = math.atan2(sum(math.sin(p[3]) for p in ps), sum(math.cos(p[3]) for p in ps))
            return mx, my, myaw

        a, b = mean_pose(old), mean_pose(new)
        return (math.hypot(b[0] - a[0], b[1] - a[1]) < still_win_pos_m
                and abs(wrap_angle(b[2] - a[2])) < still_win_yaw_rad)


    def is_held_still(self, now):
        '''True once the eBot stands still: filtered speeds low for still_hold_s, or the pose window agrees.'''
        twist_still = False
        if self.lin_speed < still_lin_mps and self.ang_speed < still_ang_rps:
            if self.still_since is None:
                self.still_since = now
            twist_still = now - self.still_since >= still_hold_s
        else:
            self.still_since = None
        return twist_still or self.pose_window_still(now)


    def check_new_run(self):
        '''3B: the simulation clock jumping back means the world was restarted: begin a fresh lap.'''
        now = self.now_s()
        if now < self.last_now - 5.0:
            self.get_logger().warn('Simulation clock went back: new run, resetting the lap.')
            self.reset_run()
        self.last_now = now


    def reset_run(self):
        '''3B: forget everything about the previous lap (the map is replaced by mapcb).'''
        self.step = 0
        self.path_published = False
        self.end_yaws = [0.0]
        self.still_since = None
        self.next_plan_time = 0.0
        self.last_warn_time = -1e9
        self.last_wait_log = -1e9
        self.ore_pending = False
        self.ore_done = False
        self.ore_done_at = 0.0
        self.ore_tries = 0
        self.ore_next_try = 0.0
        self.package_lifted = False
        self.arm_near_done = False
        self.arm_near_done_t = 0.0
        self.arm_wait_t0 = None
        self.preplanned = None
        self.finished = False
        self.lin_speed = 0.0
        self.ang_speed = 0.0
        self.pose_hist.clear()
        self.announce_at_arm(False)                 # clears the old latched True


    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, step by step.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Nothing here should raise: an uncaught exception would kill the node.
        try:
            self.check_new_run()
            self.plan_cycle()
        except Exception as err:
            self.get_logger().error(f'Planning cycle failed: {err}')

        ############################################


    def plan_cycle(self):
        '''One planning cycle: publish the step's path, wait for it to be driven, move on.'''

        if self.grid is None or self.odom is None or self.finished:
            return

        now = self.now_s()
        held = self.is_held_still(now)
        start, end = steps[self.step]

        # --- 1. standing still at the start of the step: plan and publish, once ---
        if not self.path_published:
            if self.step == HOME_STEP and not self.package_lifted:
                # the eBot stays where it stopped until the package is off its deck
                if now - self.last_wait_log > 5.0:
                    self.get_logger().info('Beside the arm: waiting for the arm to lift the package.')
                    self.last_wait_log = now
                return
            if self.step == ARM_STEP:
                # hold the package at the ore drop pose until the arm is on its last ore, so the
                # eBot is not driving about (or parked in the arm's way) while it still sorts
                if self.arm_wait_t0 is None:
                    self.arm_wait_t0 = now
                released = self.arm_near_done and now - self.arm_near_done_t >= arm_release_delay_s
                if not released and now - self.arm_wait_t0 < arm_wait_max_s:
                    if now - self.last_wait_log > 5.0:
                        self.get_logger().info('Holding the package: waiting for the arm to reach its last ore.')
                        self.last_wait_log = now
                    return
                if not released:
                    self.get_logger().warn('Arm never reported its last ore: setting off anyway.')
            if not held or now < self.next_plan_time:
                return
            if math.hypot(self.x - start[0], self.y - start[1]) > end_pos_tol_m:
                if now - self.last_warn_time > 3.0:
                    self.get_logger().warn('Waiting for the eBot to be at the start of the step.')
                    self.last_warn_time = now
                return

            pre = self.preplanned
            if pre is not None and pre[0] == self.step and pre[1] == self.map_version:
                points = pre[2]                                     # planned while the last step was driven
                self.get_logger().info(f'Step {self.step + 1}: using the path planned in advance.')
            else:
                points = self.plan_path(start, end)
            self.preplanned = None
            if points is None:
                self.get_logger().warn(f'Step {self.step + 1}: no path found, retrying.')
                self.next_plan_time = now + replan_retry_s
                return

            start_yaw, end_yaw, self.end_yaws = self.pick_yaws(start, end, points)
            self.publish_path(points, (start[0], start[1], start_yaw), (end[0], end[1], end_yaw))
            self.path_published = True
            if self.step == HOME_STEP and self.at_arm_announced:
                self.announce_at_arm(False)                         # leaving the arm
            self.get_logger().info(f'Step {self.step + 1}: path published.')
            # plan the NEXT step now, while this one is driven: no planning pause at the next stop
            if self.step + 1 < len(steps):
                n_start, n_end = steps[self.step + 1]
                n_points = self.plan_path(n_start, n_end)
                if n_points is not None:
                    self.preplanned = (self.step + 1, self.map_version, n_points)
            return

        # --- 2. the follower is driving: wait until the eBot stands on the end pose ---
        if not held:
            return
        if math.hypot(self.x - end[0], self.y - end[1]) > end_pos_tol_m:
            return
        if not any(abs(wrap_angle(self.yaw - yaw)) <= end_yaw_tol_rad for yaw in self.end_yaws):
            return

        # --- 3. step done ---
        if self.step == 0:                                          # ore drop pose: package first
            if not self.ore_done:
                self.request_ore_package()
                return
            if now - self.ore_done_at < ore_settle_s:
                return

        if self.step == ARM_STEP and not self.at_arm_announced:
            self.announce_at_arm(True)                              # the arm may take the package now

        self.get_logger().info(f'Step {self.step + 1} finished.')
        self.step += 1
        self.path_published = False
        if self.step >= len(steps):
            self.finished = True
            self.get_logger().info('Lap complete.')
            pass                                                    # timer stays alive to notice a new run


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task
    '''

    rclpy.init(args=sys.argv)                                           # initialisation

    node = rclpy.create_node('ebot_planner_process')                    # creating ROS node

    node.get_logger().info('Node created: eBot planner process')        # logging information

    ebot_planner_class = ebot_planner()                                 # creating a new object for class 'ebot_planner'

    try:
        rclpy.spin(ebot_planner_class)                                  # spining on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        ebot_planner_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                            # shutdown process


if __name__ == '__main__':

    main()