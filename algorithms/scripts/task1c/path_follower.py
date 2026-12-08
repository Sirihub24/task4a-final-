#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    path_follower.py
# Functions:
#			        clamp, wrap_angle, inflate_mask, ebot_nav.pathcb, ebot_nav.mapcb,
#                   ebot_nav.odomcb, ebot_nav.scancb, ebot_nav.process_navigation,
#                   ebot_nav.world_to_cell, ebot_nav.cell_to_world, ebot_nav.astar,
#                   ebot_nav.plan_leg, ebot_nav.update_lidar_mount,
#                   ebot_nav.front_clearance, ebot_nav.pursuit_target,
#                   ebot_nav.advance_waypoints, ebot_nav.navigate, ebot_nav.stop_base, main
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /map, /odom, /scan, /tf ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import heapq
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from rclpy.qos import (qos_profile_sensor_data, QoSProfile, HistoryPolicy,
                       ReliabilityPolicy, DurabilityPolicy)
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


##################### TASK CONSTANTS #######################

# The route is published here ONCE, before your node starts, and held for late
# subscribers. An ordinary subscription waits forever for a message already sent.
path_topic = '/ebot_path'
map_topic = '/map'

odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'

# What /cmd_vel accepts. The base clips anything beyond these, and clipping one of the
# two changes their ratio - which is the arc the base actually drives.
max_linear_mps = 0.5
max_angular_rps = 1.0

# ---- Controller tuning (our own constants) ----
drive_linear_mps = 0.30           # cruise speed (below max_linear_mps)
kp_heading = 1.8                  # heading error -> turn rate
rotate_in_place_err_rad = 0.7     # above this heading error: stop and turn first
lookahead_m = 0.45                # pure pursuit lookahead distance
approach_gain = 1.0               # speed = gain * distance when close to a waypoint
min_approach_mps = 0.08           # slowest approach speed

reach_tol_m = 0.20                # take next waypoint inside this (bonus needs < 0.3 m)
final_tol_m = 0.10                # stop tolerance on the last waypoint

# ---- Map / planning ----
occupied_threshold = 50           # occupancy value counted as a rock
inflation_radius_m = 0.40         # robot half-width (widest part, see URDF) + margin
reduced_inflation_m = 0.28        # fallback if no route exists with the full margin
clear_radius_m = 0.25             # un-block area around start and goal cells

# ---- Lidar safety layer ----
safety_dist_m = 0.40              # stop and turn away inside this distance
slow_dist_m = 0.80                # start slowing down inside this distance
front_half_angle_rad = 0.45       # half-width of the "ahead" cone
reactive_turn_rps = 0.6           # turn rate while avoiding
replan_cooldown_s = 1.0           # minimum time between re-plans

neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1),
              (-1, -1), (-1, 1), (1, -1), (1, 1)]


##################### HELPER FUNCTIONS #######################

def clamp(value, low, high):
    '''Limit value to the range [low, high].'''
    return max(low, min(high, value))


def wrap_angle(angle):
    '''Wrap an angle to [-pi, pi] so the base never turns the long way round.'''
    return math.atan2(math.sin(angle), math.cos(angle))


def inflate_mask(occupied, radius_cells):
    '''
    Description:    Grow every rock cell by radius_cells (disc shaped).

    Args:
        occupied (ndarray):     Boolean grid, True where there is a rock
        radius_cells (float):   Inflation radius in cells

    Returns:
        ndarray:    Boolean grid of cells the base centre must not enter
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


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the eBot along the route
                    published on /ebot_path, through its waypoints, in order.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        # Latched topics (/ebot_path, /map) are held for late subscribers, so the
        # subscription must offer TRANSIENT_LOCAL durability to receive them.
        latched_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, latched_qos)
        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                      # the eBot drives on what you publish here

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.timer = self.create_timer(control_rate, self.process_navigation)           # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.route = None                                                               # the route to drive (from pathcb())
        self.odom = None                                                                # where the base is (from odomcb())
        self.scan = None                                                                # what the lidar sees (from scancb())

        ############ ADD YOUR CODE HERE ############

        # Waypoints as (x, y) tuples, and which one we are heading for
        self.waypoints = []
        self.wp_index = 0

        # Map: inflated obstacle masks and the grid geometry
        self.map_info = None
        self.mask_full = None
        self.mask_reduced = None

        # Base pose (from odom)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.base_frame = None

        # Lidar: valid points in the lidar frame, and where the lidar sits on the base
        self.scan_px = None
        self.scan_py = None
        self.lidar_frame = None
        self.lidar_mount = None                  # (tx, ty, yaw) of lidar in base frame, from /tf
        self.range_max = 8.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Local A* route for the current leg
        self.local_route = None
        self.local_idx = 0
        self.last_replan_time = -1e9

        self.finished = False
        self.logged_ready = False

        ############################################


    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Use this function to receive the waypoints the eBot has to drive.

        Args:
            data (Path):    The route, as a sequence of poses

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Take the route once. Replacing it mid-run resets whatever we keep with it.
        if self.route is not None:
            return

        self.route = data
        self.waypoints = [(p.pose.position.x, p.pose.position.y) for p in data.poses]
        self.wp_index = 0
        self.get_logger().info(
            f'Route received: {len(self.waypoints)} waypoints in frame "{data.header.frame_id}"')

        ############################################


    def mapcb(self, data):
        '''
        Description:    Callback function for the occupancy grid (rock layout).
                        Builds the inflated obstacle masks used by the planner.

        Args:
            data (OccupancyGrid):    The rock layout

        Returns:
        '''

        if self.map_info is not None:
            return

        info = data.info
        grid = np.array(data.data, dtype=np.int16).reshape(info.height, info.width)   # row-major
        occupied = grid >= occupied_threshold
        self.mask_full = inflate_mask(occupied, inflation_radius_m / info.resolution)
        self.mask_reduced = inflate_mask(occupied, reduced_inflation_m / info.resolution)
        self.map_info = info
        self.get_logger().info(
            f'Map received: {info.width}x{info.height} cells at {info.resolution} m/cell')


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is.

        Args:
            data (Odometry):    Pose and velocity of the base

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.odom = data
        pose = data.pose.pose
        self.x = pose.position.x
        self.y = pose.position.y
        q = pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if data.child_frame_id:
            self.base_frame = data.child_frame_id

        ############################################


    def scancb(self, data):
        '''
        Description:    Callback function for the lidar topic.
                        Use this function to receive what the lidar currently sees.

        Args:
            data (LaserScan):    One lidar sweep

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.scan = data
        self.lidar_frame = data.header.frame_id
        self.range_max = data.range_max

        ranges = np.array(data.ranges, dtype=np.float64)
        angles = data.angle_min + data.angle_increment * np.arange(len(ranges))     # 0 is straight ahead

        # Keep only real measurements: inf means "no return", not "clear at 0 m"
        valid = np.isfinite(ranges) & (ranges >= data.range_min) & (ranges <= data.range_max)
        ranges = ranges[valid]
        angles = angles[valid]

        # Beam end points in the LIDAR frame (converted to the base frame when used)
        self.scan_px = ranges * np.cos(angles)
        self.scan_py = ranges * np.sin(angles)

        self.update_lidar_mount()

        ############################################


    def update_lidar_mount(self):
        '''
        Description:    Look up where the lidar is mounted on the base from /tf (once).
                        Until it is found, the lidar is assumed to sit at the base centre.
        '''
        if self.lidar_mount is not None or self.base_frame is None or not self.lidar_frame:
            return
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.lidar_frame, rclpy.time.Time())
        except Exception:
            return
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.lidar_mount = (tf.transform.translation.x, tf.transform.translation.y, yaw)
        self.get_logger().info(
            f'Lidar mount from /tf: x={self.lidar_mount[0]:.3f} '
            f'y={self.lidar_mount[1]:.3f} yaw={yaw:.3f}')


    def front_clearance(self):
        '''
        Description:    Distances are measured from the BASE centre, not the lidar.

        Returns:
            (closest, turn_dir):  nearest obstacle in the cone ahead (inf if none) and
                                  the direction to turn (+1 left, -1 right) to go round it
        '''
        if self.scan_px is None or self.scan_px.size == 0:
            return float('inf'), 1.0

        tx, ty, myaw = self.lidar_mount if self.lidar_mount is not None else (0.0, 0.0, 0.0)
        bx = tx + self.scan_px * math.cos(myaw) - self.scan_py * math.sin(myaw)
        by = ty + self.scan_px * math.sin(myaw) + self.scan_py * math.cos(myaw)
        rng = np.hypot(bx, by)
        ang = np.arctan2(by, bx)

        front = np.abs(ang) < front_half_angle_rad
        closest = float(rng[front].min()) if front.any() else float('inf')

        left = (ang > 0.1) & (ang < 1.5)
        right = (ang < -0.1) & (ang > -1.5)
        left_room = float(rng[left].min()) if left.any() else self.range_max
        right_room = float(rng[right].min()) if right.any() else self.range_max
        return closest, (1.0 if left_room >= right_room else -1.0)


    def world_to_cell(self, x, y):
        '''World (x, y) -> (row, col) using the map origin; None if outside the grid.'''
        info = self.map_info
        col = int(math.floor((x - info.origin.position.x) / info.resolution))
        row = int(math.floor((y - info.origin.position.y) / info.resolution))
        if 0 <= row < info.height and 0 <= col < info.width:
            return (row, col)
        return None


    def cell_to_world(self, cell):
        '''(row, col) -> world coordinates of the cell centre.'''
        info = self.map_info
        return (info.origin.position.x + (cell[1] + 0.5) * info.resolution,
                info.origin.position.y + (cell[0] + 0.5) * info.resolution)


    def astar(self, mask, start_xy, goal_xy):
        '''
        Description:    8-connected A* on an inflated obstacle mask.

        Returns:
            list of (x, y) from start to goal, or None if there is no route
        '''
        start = self.world_to_cell(*start_xy)
        goal = self.world_to_cell(*goal_xy)
        if start is None or goal is None:
            return None

        mask = mask.copy()
        clear = int(math.ceil(clear_radius_m / self.map_info.resolution))
        for row, col in (start, goal):
            mask[max(row - clear, 0):row + clear + 1,
                 max(col - clear, 0):col + clear + 1] = False

        height, width = mask.shape
        open_heap = [(0.0, start)]
        cost = {start: 0.0}
        parent = {}
        found = False
        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                found = True
                break
            for d_row, d_col in neighbours:
                nxt = (current[0] + d_row, current[1] + d_col)
                if not (0 <= nxt[0] < height and 0 <= nxt[1] < width):
                    continue
                if mask[nxt]:
                    continue
                new_cost = cost[current] + math.hypot(d_row, d_col)
                if nxt not in cost or new_cost < cost[nxt]:
                    cost[nxt] = new_cost
                    parent[nxt] = current
                    heuristic = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                    heapq.heappush(open_heap, (new_cost + heuristic, nxt))
        if not found:
            return None

        cells = [goal]
        while cells[-1] != start:
            cells.append(parent[cells[-1]])
        cells.reverse()
        path = [self.cell_to_world(c) for c in cells]
        path[-1] = goal_xy                      # finish exactly on the waypoint
        return path


    def plan_leg(self):
        '''Plan from the base to the current waypoint around the rocks.'''
        goal = self.waypoints[self.wp_index]
        path = self.astar(self.mask_full, (self.x, self.y), goal)
        if path is None:
            path = self.astar(self.mask_reduced, (self.x, self.y), goal)
        if path is None:
            self.get_logger().warn('No collision-free route found, driving straight.')
            path = [(self.x, self.y), goal]
        self.local_route = path
        self.local_idx = 0
        self.last_replan_time = self.get_clock().now().nanoseconds * 1e-9


    def pursuit_target(self):
        '''Pick the lookahead point on the planned route (pure pursuit).'''
        route = self.local_route
        while (self.local_idx < len(route) - 1 and
               math.hypot(route[self.local_idx][0] - self.x,
                          route[self.local_idx][1] - self.y) < 0.15):
            self.local_idx += 1
        for idx in range(self.local_idx, len(route)):
            if math.hypot(route[idx][0] - self.x, route[idx][1] - self.y) >= lookahead_m:
                self.local_idx = idx
                return route[idx]
        return route[-1]


    def advance_waypoints(self):
        '''Take the next waypoint when the current one is done, strictly in order.'''
        while not self.finished:
            wx, wy = self.waypoints[self.wp_index]
            distance = math.hypot(wx - self.x, wy - self.y)
            if self.wp_index == len(self.waypoints) - 1:
                if distance < final_tol_m:
                    self.finished = True
                    self.get_logger().info('Last waypoint reached. Stopping.')
                return
            if distance < reach_tol_m:
                self.get_logger().info(f'Waypoint {self.wp_index + 1} reached ({distance:.2f} m).')
                self.wp_index += 1
                self.local_route = None
            else:
                return


    def stop_base(self):
        '''Publish zero velocity.'''
        self.cmd_pub.publish(Twist())


    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Nothing here may raise: an uncaught exception would leave the base coasting.
        try:
            self.navigate()
        except Exception as err:
            self.get_logger().error(f'Navigation cycle failed: {err}')
            self.stop_base()

        ############################################


    def navigate(self):
        '''One control cycle: pick the target, decide two numbers, publish them.'''

        # Wait until route, map, odometry and scan have all arrived
        if (self.route is None or self.map_info is None or
                self.odom is None or self.scan is None or not self.waypoints):
            return
        if not self.logged_ready:
            self.get_logger().info('All inputs received, starting to drive.')
            self.logged_ready = True

        if self.finished:
            self.stop_base()
            return

        self.advance_waypoints()
        if self.finished:
            self.stop_base()
            return

        if self.local_route is None:
            self.plan_leg()

        # --- steer towards the lookahead point ---
        target_x, target_y = self.pursuit_target()
        heading_err = wrap_angle(math.atan2(target_y - self.y, target_x - self.x) - self.yaw)
        goal_x, goal_y = self.waypoints[self.wp_index]
        goal_dist = math.hypot(goal_x - self.x, goal_y - self.y)

        angular = kp_heading * heading_err
        if abs(heading_err) > rotate_in_place_err_rad:
            linear = 0.0                                    # turn on the spot first
        else:
            linear = drive_linear_mps * max(0.0, math.cos(heading_err))
            linear = min(linear, max(min_approach_mps, approach_gain * goal_dist))

        # --- lidar safety layer ---
        closest, turn_dir = self.front_clearance()
        if linear > 0.0:
            now = self.get_clock().now().nanoseconds * 1e-9
            if closest < safety_dist_m:
                linear = 0.0
                angular = turn_dir * reactive_turn_rps
                if now - self.last_replan_time > replan_cooldown_s:
                    self.local_route = None                 # plan again from the new pose
            elif closest < slow_dist_m:
                scale = (closest - safety_dist_m) / (slow_dist_m - safety_dist_m)
                linear *= clamp(scale, 0.3, 1.0)

        # --- keep the command inside the limits ---
        cmd = Twist()
        cmd.linear.x = float(clamp(linear, 0.0, max_linear_mps))
        cmd.angular.z = float(clamp(angular, -max_angular_rps, max_angular_rps))
        self.cmd_pub.publish(cmd)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ebot_nav_process')                    # creating ROS node

    node.get_logger().info('Node created: eBot navigation process') # logging information

    ebot_nav_class = ebot_nav()                                     # creating a new object for class 'ebot_nav'

    try:
        rclpy.spin(ebot_nav_class)                                  # spining on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        ebot_nav_class.stop_base()                                  # never leave the base coasting
        ebot_nav_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                        # shutdown process


if __name__ == '__main__':

    main()