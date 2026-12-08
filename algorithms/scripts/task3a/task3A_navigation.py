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
# Filename:		    task3A_navigation.py
# Functions:
#			        clamp, wrap_angle, ebot_nav.pathcb, ebot_nav.odomcb, ebot_nav.densify,
#                   ebot_nav.closest_index, ebot_nav.lookahead_point, ebot_nav.process_navigation,
#                   ebot_nav.navigate, ebot_nav.rotate_towards, ebot_nav.stop_base, main
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy


##################### TASK CONSTANTS #######################

# Every step's path is published here by the planner and held for late subscribers.
# An ordinary subscription waits forever for a message already sent.
path_topic = '/ebot_path'

odom_topic = '/odom'
cmd_topic = '/cmd_vel'

# What /cmd_vel accepts. The base clips anything beyond these, and clipping one of the
# two changes their ratio - which is the arc the base actually drives.
max_linear_mps = 0.5
max_angular_rps = 1.0

# ---- Controller tuning (our own constants) ----
drive_linear_mps = 0.30           # cruise speed (below max_linear_mps)
lookahead_m = 0.30                # pure pursuit lookahead distance along the path (short = hugs the path)
kp_heading = 1.6                  # heading error -> turn rate while driving
kp_rotate = 1.5                   # heading error -> turn rate while turning on the spot
min_rotate_rps = 0.12             # slowest turn on the spot (so it never stalls short)
rotate_start_err_rad = 0.12       # at the start of a step: turn on the spot until within this
rotate_lost_err_rad = 0.90        # while driving: above this, stop and turn on the spot again
rotate_resume_err_rad = 0.35      # ... and drive on again below this
slow_turn_err_rad = 1.0           # speed falls to its floor as the heading error nears this
approach_gain = 0.9               # speed = gain * distance to the end, near the end
min_approach_mps = 0.08           # slowest approach speed

path_spacing_m = 0.05             # the path is re-sampled to this spacing
search_window = 80                # points ahead of the last match searched for the nearest one
end_tol_m = 0.04                  # position tolerance on the last point
end_along_tol_m = 0.01            # ... or already past it (along the final heading) ...
end_past_dist_m = 0.12            # ... and no further than this from it
final_yaw_tol_rad = 0.03          # stop turning on the spot within this of the end yaw
final_yaw_resume_rad = 0.10       # ... and turn again if it drifts past this


##################### HELPER FUNCTIONS #######################

def clamp(value, low, high):
    '''Limit value to the range [low, high].'''
    return max(low, min(high, value))


def wrap_angle(angle):
    '''Wrap an angle to [-pi, pi] so the base never turns the long way round.'''
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the eBot along the path
                    published on /ebot_path, exactly as published, one step at a time.
                    Task 3A: after the leg to the arm it stays in DONE (zero velocity, so it
                    holds still under the arm) until the planner publishes the leg home, which
                    it does only once the arm has lifted the package.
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

        # /ebot_path is held for late subscribers, so the subscription must offer
        # TRANSIENT_LOCAL durability to receive it.
        latched_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                      # the eBot drives on what you publish here

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.timer = self.create_timer(control_rate, self.process_navigation)           # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.route = None                                                               # the path being driven (from pathcb())
        self.odom = None                                                                # where the base is (from odomcb())

        ############ ADD YOUR CODE HERE ############

        # Base pose (from odom)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        # The path being driven: dense points, how far along each one is, and the end pose
        self.points = []
        self.cum = []                           # cum[i] = distance along the path to points[i]
        self.near_idx = 0                       # nearest point so far (only moves forward)
        self.end_dir = 0.0                      # direction of the last stretch of the path
        self.end_yaw = 0.0                      # yaw of the last pose
        self.path_sig = None                    # tells a new path from the same one arriving twice

        # IDLE: nothing to drive.  ALIGN: turn on the spot to face the path.
        # TRACK: follow the path.  FINAL: at the end point, turn to the end yaw.  DONE: finished.
        self.mode = 'IDLE'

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

        if not data.poses:
            return

        raw = []
        for pose in data.poses:
            point = (pose.pose.position.x, pose.pose.position.y)
            if not raw or math.hypot(point[0] - raw[-1][0], point[1] - raw[-1][1]) > 1e-4:
                raw.append(point)

        # The planner publishes one path per step: take every new one, but not the same one twice.
        signature = (len(data.poses), round(raw[0][0], 3), round(raw[0][1], 3),
                     round(raw[-1][0], 3), round(raw[-1][1], 3), len(raw))
        if signature == self.path_sig:
            return
        self.path_sig = signature

        q = data.poses[-1].pose.orientation
        self.end_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                  1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        self.points = self.densify(raw, path_spacing_m)
        self.cum = [0.0]
        for i in range(1, len(self.points)):
            self.cum.append(self.cum[-1] + math.hypot(self.points[i][0] - self.points[i - 1][0],
                                                      self.points[i][1] - self.points[i - 1][1]))
        self.near_idx = 0

        # direction of the final stretch (about 0.2 m before the end), for arriving straight
        end_x, end_y = self.points[-1]
        back = [p for p in self.points if math.hypot(end_x - p[0], end_y - p[1]) >= 0.2]
        if back:
            self.end_dir = math.atan2(end_y - back[-1][1], end_x - back[-1][0])
        else:
            self.end_dir = self.end_yaw

        self.route = data
        self.mode = 'ALIGN' if self.cum[-1] > 0.10 else 'FINAL'
        self.get_logger().info(
            f'Path received: {len(data.poses)} poses, {self.cum[-1]:.2f} m, '
            f'frame "{data.header.frame_id}", end yaw {self.end_yaw:.2f}')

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

        self.odom = data
        pose = data.pose.pose
        self.x = pose.position.x
        self.y = pose.position.y
        q = pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        ############################################


    def densify(self, raw, spacing):
        '''Put a point every 'spacing' metres along the polyline, keeping its own points.'''
        out = [raw[0]]
        for i in range(1, len(raw)):
            p, q = out[-1], raw[i]
            seg = math.hypot(q[0] - p[0], q[1] - p[1])
            n = int(seg // spacing)
            for k in range(1, n + 1):
                t = k * spacing / seg
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-6:
                out.append(q)
        return out


    def closest_index(self):
        '''Nearest path point to the base, searched ahead of the last match only.'''
        best = self.near_idx
        best_d = float('inf')
        last = min(len(self.points), self.near_idx + search_window)
        for i in range(self.near_idx, last):
            d = math.hypot(self.points[i][0] - self.x, self.points[i][1] - self.y)
            if d < best_d:
                best, best_d = i, d
        return best


    def lookahead_point(self, idx):
        '''The point lookahead_m further along the path than point 'idx' (or the end).'''
        target = self.cum[idx] + lookahead_m
        for i in range(idx, len(self.points)):
            if self.cum[i] >= target:
                return self.points[i]
        return self.points[-1]


    def rotate_towards(self, error):
        '''Turn on the spot: a command that drives 'error' (rad) to zero without stalling.'''
        rate = kp_rotate * error
        if abs(rate) < min_rotate_rps:
            rate = math.copysign(min_rotate_rps, error)
        return clamp(rate, -max_angular_rps, max_angular_rps)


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

        if self.odom is None or not self.points or self.mode in ('IDLE', 'DONE'):
            self.stop_base()
            return

        end_x, end_y = self.points[-1]
        dist_end = math.hypot(end_x - self.x, end_y - self.y)
        along_end = (end_x - self.x) * math.cos(self.end_dir) + (end_y - self.y) * math.sin(self.end_dir)

        linear = 0.0
        angular = 0.0

        # --- turn on the spot to face along the path before moving off ---
        if self.mode == 'ALIGN':
            self.near_idx = self.closest_index()
            tx, ty = self.lookahead_point(self.near_idx)
            error = wrap_angle(math.atan2(ty - self.y, tx - self.x) - self.yaw)
            if abs(error) < rotate_start_err_rad:
                self.mode = 'TRACK'
            else:
                angular = self.rotate_towards(error)

        # --- follow the path ---
        if self.mode == 'TRACK':
            self.near_idx = self.closest_index()
            if dist_end < end_tol_m or (along_end < end_along_tol_m and dist_end < end_past_dist_m):
                self.mode = 'FINAL'
                self.get_logger().info(f'End point reached ({dist_end:.3f} m), turning to end yaw.')
            else:
                if dist_end < 0.15:
                    desired = self.end_dir                              # arrive straight, no jitter
                else:
                    tx, ty = self.lookahead_point(self.near_idx)
                    desired = math.atan2(ty - self.y, tx - self.x)
                error = wrap_angle(desired - self.yaw)

                if abs(error) > rotate_lost_err_rad:
                    self.mode = 'ALIGN'                                 # lost the heading: turn first
                    angular = self.rotate_towards(error)
                else:
                    speed = drive_linear_mps
                    speed = min(speed, max(min_approach_mps, approach_gain * dist_end))
                    speed *= clamp(1.0 - abs(error) / slow_turn_err_rad, 0.25, 1.0)
                    linear = speed
                    angular = kp_heading * error

        # --- standing on the end point: turn to the end yaw, then stay still ---
        if self.mode == 'FINAL':
            error = wrap_angle(self.end_yaw - self.yaw)
            if dist_end > 0.25:
                self.mode = 'TRACK'                                     # got pushed away: drive back
            elif abs(error) < final_yaw_tol_rad:
                self.mode = 'DONE'
                self.get_logger().info(f'Step finished: {dist_end:.3f} m and {error:.3f} rad from the end pose.')
            else:
                angular = self.rotate_towards(error)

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