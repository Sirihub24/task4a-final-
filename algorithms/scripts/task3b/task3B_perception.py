#!/usr/bin/env python3

'''
*****************************************************************************************
*
*                   ===============================================
*                         StrataCobot (SC) Theme (eYRC 2026-27)
*                   ===============================================
*
*  This script implements Task 3A (perception) of StrataCobot (SC) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          1877
# Author List:      Siri Mahantesh Kittur Math
# Filename:         task3B_perception.py
# Functions:        find_candidates, find_package_blobs, quat_to_rot
#                   (class ore_tf) depthimagecb, colorimagecb, caminfocb, depth_at,
#                                  pixel_to_base, track, publish_ores, ebotatarmcb, packageliftedcb,
#                                  locate_package, process_package, process_image
# Nodes:
#                   Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /ebot_at_arm, /package_lifted,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]

# APPROACH
# --------
# Detection is the Task 1A colour + shape pipeline (HSV masks inside the conveyor region,
# area / bounding-box / aspect / solidity / rectangularity filters, bounding-box centre of the
# coloured TOP face), because that code already scored. What is new for Task 2A:
#
#   * Ores are static on the conveyor until the arm lifts them, so each ore is NAMED once at the
#     start, its position is the MEDIAN of SETTLE_SAMPLES frames, and that settled value is then
#     published on every cycle ("keep publishing a settled estimate", Task 1A). Nothing the arm
#     does afterwards (occlusion, a carried ore crossing the image) can move a published ore.
#   * Names are <kind>_ore_<n>, n = 1 or 2 by increasing image-x (an ore that appears later gets
#     the free number). A name is never reused for a different ore.
#   * The transform is stamped with the camera image stamp (simulation time).
#   * The debug window is optional and can never crash the node (headless runs).
#
# NEW FOR TASK 3A - the ore package (black block, one PINK top face, 177.8 x 139.7 x 76.2 mm):
#   * It is looked for over the WHOLE image (the eBot stops in front of the arm, not on the conveyor),
#     with a magenta HSV band, and only while the planner says the eBot stands beside the arm
#     (/ebot_at_arm, latched Bool).
#   * Every pink pixel of the blob is back-projected into base_link. Points outside the box where the
#     eBot's deck can be are thrown away (this also drops the purple crusher hopper), the highest
#     points are kept (the top face) and their median is the top-face centre.
#   * The estimate is frozen once PKG_SETTLE_SAMPLES steady frames agree, then published as
#     'ore_package' every cycle (also while the arm hides it), until the arm reports the package
#     lifted on /package_lifted. After that it is never published again.


################### IMPORT MODULES #######################

import rclpy
import sys
import time
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'
base_frame = 'base_link'

# HSV bands (OpenCV: H 0-179). These are the Task 1A bands, which scored on this camera.
hsv_bounds = {
    'azurite_ore':    ((95, 100, 60),  (130, 255, 255)),
    'malachite_ore':  ((40, 100, 40),  (85, 255, 255)),
    'vanadinite_ore': ((5, 100, 60),   (25, 255, 255)),
}
bgr_draw_color = {
    'azurite_ore':    (255, 120, 0),
    'malachite_ore':  (0, 220, 0),
    'vanadinite_ore': (0, 140, 255),
}

# Conveyor region as fractions of the image (x1, y1, x2, y2) - Task 1A value.
# The terrain has the same hue as the orange ore, so the region matters. If your 2A camera view
# differs from 1A, look at /tmp/task3a_perception.png and adjust.
ROI_FRAC = (0.60, 0.35, 1.00, 1.00)   # only the conveyor: the right-hand part of the image

# Shape filters on the coloured top face (Task 1A values), pixels.
MIN_AREA, MAX_AREA = 50, 9000
MIN_SIDE, MAX_SIDE = 10, 160
MIN_ASPECT, MAX_ASPECT = 0.35, 3.0
MIN_SOLIDITY = 0.45
MIN_RECTANGULARITY = 0.35
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))   # opening only: a closing joins the orange ore face to the orange Mars floor across its thin black rim
ORES_PER_TYPE = 2
CANDIDATES_PER_TYPE = 20    # the Mars floor has orange patches bigger than the ore: look at many blobs, the 3D filter keeps the belt ones

# Depth: median of a (2R+1)^2 window around the top-face centre.
DEPTH_WINDOW_R = 4              # 3B: noisier depth, wider median window
DEPTH_MIN_VALID = 5
DEPTH_RANGE_M = (0.05, 10.0)

# Centre of the top face: the measured top-face depth needs no shift (Task 2A marks the top face).
TOP_FACE_Z_CORRECTION = 0.0

# Height window for a real ore's top face in base_link. The conveyor is flat, so every ore top
# face sits at z = -0.064 m (seen in the Task 2A world: ore centre 0.7788 + 38.1 mm - arm base
# 0.8825). A blob far from that height is something else with the same colour (orange terrain
# on the ground reads about -0.55 m, a carried ore reads above the conveyor) and is ignored.
ORE_TOP_Z_RANGE = (-0.15, 0.03)

# Where an ore can be: on the conveyor belt. From the world file the belt covers x_w -1.750..-0.442,
# y_w 0.933..1.392; base_link has the same axis directions as the world, origin (-0.597278, 1.8653),
# so x_b = x_w + 0.597278, y_b = y_w - 1.8653. A 5 cm margin is added. This also keeps an ore that
# has been dropped in a rover bin (y_b > 0) from being named as a new ore.
ORE_X_RANGE = (-1.20, 0.20)
ORE_Y_RANGE = (-0.98, -0.42)

# Tracking / settling
MATCH_PX = 30                # a detection this close to a named ore of the same kind is that ore
AREA_GROW = 1.25             # a blob this much larger than first seen = a fuller view of the same ore
AREA_RATIO = (0.70, 1.40)    # only a blob of about the size first seen is used for the estimate
SETTLE_SAMPLES = 40          # frames in the median that fixes an ore's position
INIT_WINDOW_S = 20.0         # (not used any more: the arm hides part of the belt at times, so an ore
                             #  seen late must still be named)
NEW_ORE_Z_RANGE = (-0.10, -0.03)   # a NEW ore must lie on the belt (top face z about -0.066): an ore lifted by the
                                   # magnet is never named again as a new ore
NEW_ORE_MIN_SEP = 0.08       # m  a new ore must be this far from every ore already named. Ores touch on the belt
                             #    (centres can be only ~0.10 m apart), but an ore half hidden by the arm only
                             #    shifts its blob by < 0.05 m
NEW_ORE_STEADY_FRAMES = 8    # a new ore must be seen this many frames in a row (10 Hz) ...
NEW_ORE_STEADY_PX = 6        # ... within this many pixels of where it was first seen
LOST_TIMEOUT_S = 120.0       # stop publishing an ore not seen for this long (it was picked)
PROCESS_PERIOD_S = 0.1

# ---- Ore package (Task 3A) ----
PACKAGE_FRAME = 'ore_package'
EBOT_AT_ARM_TOPIC = '/ebot_at_arm'          # planner -> True while the eBot stands at the stop pose
PACKAGE_LIFTED_TOPIC = '/package_lifted'    # arm -> True once the package is held clear of the deck
# Pink / magenta top face (pure magenta is H 150 in OpenCV). The crusher hopper is a dull purple:
# the saturation / value floor and the 3D box below keep it out.
PKG_HSV_LO = (138, 120, 80)
PKG_HSV_HI = (172, 255, 255)
PKG_MIN_AREA = 120             # px  smallest blob looked at (the face is ~180 x 140 mm, ~2 m away)
PKG_MAX_BLOBS = 4              # largest blobs tried per frame
PKG_MAX_POINTS = 600           # pixels of a blob back-projected per frame (sub-sampled)
PKG_MIN_POINTS = 25            # valid 3D points needed to accept a blob
PKG_TOP_BAND = 0.015           # m  points this close to the highest one form the top face
# Where the package can be in base_link: on the eBot's deck at a stop pose in front of the arm.
# Generous on purpose - it only has to exclude the conveyor, the rover bins and the hopper.
PKG_X_RANGE = (0.15, 1.30)
PKG_Y_RANGE = (-0.70, 0.70)
PKG_Z_RANGE = (-0.45, 0.50)   # the deck is on top of the eBot's mast box, ~0.73 m above the floor -> top face z ~ +0.25
PKG_SETTLE_SAMPLES = 12        # steady frames whose median fixes the package position (1.2 s; each frame is a median of ~600 points)
PKG_STEADY_M = 0.03           # a frame further than this from the running median restarts the count

# Debug output
SHOW_WINDOW = True
SAVE_DEBUG_IMAGE = True
DEBUG_IMAGE_PATH = '/tmp/task3b_perception.png'
DEBUG_IMAGE_EVERY_S = 2.0


##################### FUNCTION DEFINITIONS #######################

def find_candidates(image):
    '''
    Description:    Find the coloured top face of every ore in a BGR image.

    Args:
        image                   (ndarray):  BGR colour frame

    Returns:
        candidates              (list):     dicts {type, centre (u, v), area, bbox, contour}
    '''

    ############ Function VARIABLES ############

    candidates = []

    ############ ADD YOUR CODE HERE ############

    h, w = image.shape[:2]
    x1, y1 = int(w * ROI_FRAC[0]), int(h * ROI_FRAC[1])
    x2, y2 = int(w * ROI_FRAC[2]), int(h * ROI_FRAC[3])
    roi = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    for ore_type in ore_types:
        lower, upper = hsv_bounds[ore_type]
        mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 40:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            why = None
            if area < MIN_AREA or area > MAX_AREA:
                why = 'area'
            elif bw < MIN_SIDE or bh < MIN_SIDE or bw > MAX_SIDE or bh > MAX_SIDE:
                why = 'side'
            elif bw / float(bh) < MIN_ASPECT or bw / float(bh) > MAX_ASPECT:
                why = 'aspect'
            else:
                hull_area = cv2.contourArea(cv2.convexHull(contour))
                if hull_area <= 0 or area / hull_area < MIN_SOLIDITY:
                    why = 'solidity'
                elif area / float(bw * bh) < MIN_RECTANGULARITY:
                    why = 'rectangularity'
            if why:
                cm = np.zeros(mask.shape, np.uint8)
                cv2.drawContours(cm, [contour], -1, 255, -1)
                mh = cv2.mean(hsv, mask=cm)
                _log_reject(ore_type, why, area, x + x1, y + y1, bw, bh, mh)
                continue
            aspect = bw / float(bh)
            # centre of the bounding box of the coloured face (stable when part of the face is masked out)
            found.append({
                'type': ore_type,
                'centre': (int(x + bw / 2.0 + x1), int(y + bh / 2.0 + y1)),
                'area': float(area),
                'bbox': (x + x1, y + y1, bw, bh),
                'contour': contour + np.array([[[x1, y1]]]),
            })
        found.sort(key=lambda c: c['area'], reverse=True)
        candidates.extend(found[:CANDIDATES_PER_TYPE])

    ############################################

    return candidates


def find_package_blobs(image):
    '''
    Description:    Find the pink top face of the ore package anywhere in a BGR image.

    Args:
        image                   (ndarray):  BGR colour frame

    Returns:
        blobs                   (list):     contours (largest first) of pink blobs above PKG_MIN_AREA
    '''
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(PKG_HSV_LO, dtype=np.uint8), np.array(PKG_HSV_HI, dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = [c for c in contours if cv2.contourArea(c) >= PKG_MIN_AREA]
    blobs.sort(key=cv2.contourArea, reverse=True)
    return blobs[:PKG_MAX_BLOBS]


_REJ_T = [0.0]


def _log_reject(ore_type, why, area, x, y, bw, bh, mh):
    now = time.time()
    if now - _REJ_T[0] < 5.0:
        return
    _REJ_T[0] = now
    return
    print(f'[shape reject] {ore_type}: {why}  area={area:.0f}  box x={x} y={y} w={bw} h={bh}  meanHSV=({mh[0]:.0f},{mh[1]:.0f},{mh[2]:.0f})', flush=True)


def quat_to_rot(qx, qy, qz, qw):
    '''
    Description:    3x3 rotation matrix of a quaternion (x, y, z, w).
    '''
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ])


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to detect the ores in the cell and
                    broadcast a transform for each one.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        # Handover flags: published once and held for late subscribers
        latched_qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                                 reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.at_arm_sub = self.create_subscription(Bool, EBOT_AT_ARM_TOPIC, self.ebotatarmcb, latched_qos)
        self.lifted_sub = self.create_subscription(Bool, PACKAGE_LIFTED_TOPIC, self.packageliftedcb, latched_qos)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = PROCESS_PERIOD_S                                        # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # creating a timer based function which gets called every 'image_processing_rate' seconds

        self.cv_image = None                                                            # colour raw image variable (from colorimagecb())
        self.depth_image = None                                                         # depth image variable (from depthimagecb())
        self.cam_info = None                                                            # camera intrinsics variable (from caminfocb())

        ############ ADD YOUR CODE HERE ############

        self.fx = self.fy = self.cx = self.cy = None        # intrinsics, read from the topic
        self.optical_frame = None                           # frame_id of the colour image
        self.latest_stamp = None                            # stamp of the newest colour image (sim time)

        # Named ores {ore_type: [ {'id', 'px', 'area', 'samples', 'pos', 'frozen', 'last_seen'} ]}
        self.tracked = {t: [] for t in ore_types}
        self.init_deadline = None                           # monotonic time the naming window closes
        self.last_warn = 0.0
        self.last_save = 0.0
        self.last_report = 0.0
        self.frame_no = 0
        self.pending = {}
        self.window_ok = SHOW_WINDOW

        # Ore package
        self.ebot_at_arm = False                            # eBot standing at its stop pose beside the arm
        self.package_lifted = False                         # the arm has the package: stop publishing it
        self.pkg_samples = []                               # steady top-face estimates (base_link)
        self.pkg_pos = None                                 # frozen top-face centre
        self.pkg_px = None                                  # where it was seen (debug drawing)
        self.pkg_last_log = 0.0
        self.last_stamp_s = 0.0                             # 3B: newest image stamp (a jump back = new run)

        ############################################


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Use this function to receive the depth image and convert it to a CV2 image.

        Args:
            data (Image):    Input depth image frame received from the aligned depth camera topic

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f'depth conversion failed: {e}')
            return

        # 16UC1 is millimetres, 32FC1 is already metres. Work in metres from here on.
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) / 1000.0
        else:
            depth = depth.astype(np.float32)
        self.depth_image = depth

        ############################################


    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Use this function to receive the raw image and convert it to a CV2 image.

        Args:
            data (Image):    Input coloured raw image frame received from the image_raw camera topic

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'colour conversion failed: {e}')
            return
        self.optical_frame = data.header.frame_id
        self.latest_stamp = data.header.stamp

        ############################################


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic.
                        Use this function to receive the camera's intrinsic parameters.

        Args:
            data (CameraInfo):    Camera calibration published by the camera

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]  - read from the topic, never hardcoded
        self.fx = data.k[0]
        self.cx = data.k[2]
        self.fy = data.k[4]
        self.cy = data.k[5]
        self.cam_info = data

        ############################################


    def ebotatarmcb(self, data):
        '''
        Description:    The planner reports whether the eBot stands at its stop pose beside the arm.
        '''
        if data.data and not self.ebot_at_arm:
            self.get_logger().info('eBot is beside the arm: looking for the ore package.')
        if not data.data:
            self.pkg_samples = []
            if not self.package_lifted:
                self.pkg_pos = None
        self.ebot_at_arm = bool(data.data)


    def packageliftedcb(self, data):
        '''
        Description:    The arm reports that the package is held clear of the eBot's deck.
        '''
        if data.data and not self.package_lifted:
            self.get_logger().info(f'Package lifted by the arm: {PACKAGE_FRAME} no longer published.')
        self.package_lifted = self.package_lifted or bool(data.data)


    def depth_at(self, u, v):
        '''
        Description:    Median depth (metres) in a small window around pixel (u, v), ignoring
                        pixels with no reading. None when there is no usable reading.
        '''
        h, w = self.depth_image.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return None
        r = DEPTH_WINDOW_R
        patch = self.depth_image[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid.size < DEPTH_MIN_VALID:
            return None
        z = float(np.median(valid))
        if z < DEPTH_RANGE_M[0] or z > DEPTH_RANGE_M[1]:
            return None
        return z


    def pixel_to_base(self, u, v, z, tf):
        '''
        Description:    Deproject pixel (u, v) with depth z into the camera OPTICAL frame and
                        transform it into base_frame with the looked-up transform 'tf'.
        Returns:        numpy array [x, y, z] in base_frame
        '''
        p_cam = np.array([(u - self.cx) * z / self.fx,
                          (v - self.cy) * z / self.fy,
                          z])
        t = tf.transform.translation
        q = tf.transform.rotation
        return quat_to_rot(q.x, q.y, q.z, q.w) @ p_cam + np.array([t.x, t.y, t.z])


    def track(self, cand, pos, now):
        '''
        Description:    Give a detection its name and add it to the ore's settling median.
                        The nearest named ore of the same kind (on the PIXEL) is that ore; otherwise
                        it becomes a new ore, but only inside the naming window and while fewer than
                        two ores of this kind are named.
        '''
        ore_type, px, area = cand['type'], cand['centre'], cand['area']
        known = self.tracked[ore_type]

        best, best_d = None, 1e9
        for ore in known:
            d = math.hypot(px[0] - ore['px'][0], px[1] - ore['px'][1])
            if d < best_d:
                best, best_d = ore, d

        if best is not None and best_d <= MATCH_PX:
            best['last_seen'] = now
            if area > AREA_GROW * best['area']:
                # a clearly fuller view of the same ore (it was partly hidden when first seen):
                # start its estimate again from this view
                best['area'] = area
                best['px'] = (float(px[0]), float(px[1]))
                best['samples'] = [pos]
                best['frozen'] = False
                self.get_logger().info(f"{ore_type}_{best['id']} seen in full: estimate restarted")
                return
            if not best['frozen'] and AREA_RATIO[0] <= area / best['area'] <= AREA_RATIO[1]:
                best['samples'].append(pos)
                if len(best['samples']) >= 3:
                    best['pos'] = np.median(np.array(best['samples']), axis=0)
                if len(best['samples']) >= SETTLE_SAMPLES:
                    best['frozen'] = True
                    best['pos'] = np.median(np.array(best['samples']), axis=0)
                    p = best['pos']
                    self.get_logger().info(
                        f"{ore_type}_{best['id']} settled at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) in {base_frame}")
            return

        if len(known) < ORES_PER_TYPE:
            if not (NEW_ORE_Z_RANGE[0] <= pos[2] <= NEW_ORE_Z_RANGE[1]):
                return
            allk = [o for k in self.tracked.values() for o in k]
            for o in allk:
                q = o['pos'] if o['pos'] is not None else o['samples'][0]
                if math.hypot(pos[0] - q[0], pos[1] - q[1]) < NEW_ORE_MIN_SEP:
                    return                                  # that is a known ore, partly hidden
            # A new ore must be seen at the same pixel for a while. A blob that keeps changing
            # (the arm sweeping over an ore) is not named until it has stopped changing.
            pend = self.pending.setdefault(ore_type, [])
            hit = None
            for e in pend:
                if e['last'] >= self.frame_no - 1 and \
                        math.hypot(px[0] - e['px'][0], px[1] - e['px'][1]) <= NEW_ORE_STEADY_PX:
                    hit = e
                    break
            if hit is None:
                pend[:] = [e for e in pend if e['last'] >= self.frame_no - 1]
                pend.append({'px': (float(px[0]), float(px[1])), 'n': 1, 'last': self.frame_no})
                return
            hit['last'] = self.frame_no
            hit['n'] += 1
            if hit['n'] < NEW_ORE_STEADY_FRAMES:
                return
            pend.remove(hit)
            used = {o['id'] for o in known}
            new_id = 1 if 1 not in used else 2       # numbered from 1 in order of appearance, one per ore
            known.append({'id': new_id, 'px': (float(px[0]), float(px[1])), 'area': area,
                          'samples': [pos], 'pos': None, 'frozen': False, 'last_seen': now})
            self.get_logger().info(f'new ore named {ore_type}_{new_id}')


    def publish_ores(self, frame, now):
        '''
        Description:    Broadcast every named ore every cycle (last settled position while it is hidden).
        '''
        n = 0
        for ore_type in ore_types:
            for ore in list(self.tracked[ore_type]):
                if ore['pos'] is None:
                    continue
                if now - ore['last_seen'] > LOST_TIMEOUT_S:
                    self.tracked[ore_type].remove(ore)          # picked and gone
                    continue
                t = TransformStamped()
                t.header.stamp = self.latest_stamp
                t.header.frame_id = base_frame
                t.child_frame_id = f"{ore_type}_{ore['id']}"
                t.transform.translation.x = float(ore['pos'][0])
                t.transform.translation.y = float(ore['pos'][1])
                t.transform.translation.z = float(ore['pos'][2])
                t.transform.rotation.x = 0.0
                t.transform.rotation.y = 0.0
                t.transform.rotation.z = 0.0
                t.transform.rotation.w = 1.0                  # a legal (unit) quaternion
                self.br.sendTransform(t)
                n += 1
                if frame is not None:
                    u, v = int(ore['px'][0]), int(ore['px'][1])
                    cv2.putText(frame, f"{ore_type}_{ore['id']}", (max(u - 40, 0), v + 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return n


    def locate_package(self, contour, tf):
        '''
        Description:    Top-face centre of one pink blob in base_link, or None.
                        Every pink pixel with a valid depth is back-projected; points outside the box
                        where the eBot's deck can be are dropped; of the rest, the ones within
                        PKG_TOP_BAND of the highest form the top face, and their median is returned.
        '''
        h, w = self.depth_image.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        mask = cv2.erode(mask, MORPH_KERNEL)               # edge pixels flicker to the depth behind
        vs, us = np.nonzero(mask)
        if us.size == 0:
            return None
        if us.size > PKG_MAX_POINTS:
            pick = np.linspace(0, us.size - 1, PKG_MAX_POINTS).astype(int)
            us, vs = us[pick], vs[pick]
        z = self.depth_image[vs, us].astype(np.float64)
        ok = np.isfinite(z) & (z > DEPTH_RANGE_M[0]) & (z < DEPTH_RANGE_M[1])
        if np.count_nonzero(ok) < PKG_MIN_POINTS:
            return None
        us, vs, z = us[ok], vs[ok], z[ok]
        p_cam = np.vstack(((us - self.cx) * z / self.fx, (vs - self.cy) * z / self.fy, z))
        t = tf.transform.translation
        q = tf.transform.rotation
        p = quat_to_rot(q.x, q.y, q.z, q.w) @ p_cam + np.array([[t.x], [t.y], [t.z]])
        inside = ((p[0] >= PKG_X_RANGE[0]) & (p[0] <= PKG_X_RANGE[1]) &
                  (p[1] >= PKG_Y_RANGE[0]) & (p[1] <= PKG_Y_RANGE[1]) &
                  (p[2] >= PKG_Z_RANGE[0]) & (p[2] <= PKG_Z_RANGE[1]))
        if np.count_nonzero(inside) < PKG_MIN_POINTS:
            return None
        p = p[:, inside]
        z_top = np.percentile(p[2], 95)
        top = p[:, p[2] >= z_top - PKG_TOP_BAND]
        if top.shape[1] < PKG_MIN_POINTS // 2:
            top = p
        return np.array([np.median(top[0]), np.median(top[1]), np.median(top[2])])


    def process_package(self, frame, tf, now):
        '''
        Description:    Detect, settle and publish the ore package while the eBot stands beside the arm.
        Returns:        1 if the package transform was published this cycle, else 0
        '''
        if self.package_lifted:
            return 0

        if self.ebot_at_arm and self.pkg_pos is None and tf is not None:
            for contour in find_package_blobs(self.cv_image):
                pos = self.locate_package(contour, tf)
                if pos is None:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                self.pkg_px = (x + bw // 2, y + bh // 2)
                cv2.drawContours(frame, [contour], -1, (255, 0, 255), 2)
                if self.pkg_samples:
                    med = np.median(np.array(self.pkg_samples), axis=0)
                    if np.linalg.norm(pos - med) > PKG_STEADY_M:
                        self.pkg_samples = []               # it moved (eBot still settling): start again
                self.pkg_samples.append(pos)
                if len(self.pkg_samples) >= PKG_SETTLE_SAMPLES:
                    self.pkg_pos = np.median(np.array(self.pkg_samples), axis=0)
                    p = self.pkg_pos
                    self.get_logger().info(
                        f'{PACKAGE_FRAME} settled at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) in {base_frame}')
                break
            else:
                if now - self.pkg_last_log > 5.0:
                    self.pkg_last_log = now
                    self.get_logger().info('eBot beside the arm, but no pink top face in range yet.')

        if self.pkg_pos is None:
            return 0

        t = TransformStamped()
        t.header.stamp = self.latest_stamp
        t.header.frame_id = base_frame
        t.child_frame_id = PACKAGE_FRAME
        t.transform.translation.x = float(self.pkg_pos[0])
        t.transform.translation.y = float(self.pkg_pos[1])
        t.transform.translation.z = float(self.pkg_pos[2])
        t.transform.rotation.w = 1.0
        self.br.sendTransform(t)
        if self.pkg_px is not None:
            cv2.putText(frame, PACKAGE_FRAME, (max(self.pkg_px[0] - 40, 0), self.pkg_px[1] + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return 1


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores and publish a transform for
                        each one on its estimated position.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        if self.cv_image is None or self.depth_image is None or self.fx is None:
            return
        if self.latest_stamp is None or not self.optical_frame:
            return

        stamp_s = self.latest_stamp.sec + self.latest_stamp.nanosec * 1e-9
        if stamp_s < self.last_stamp_s - 5.0:               # 3B: the world was restarted: forget the last run
            self.get_logger().warn('Image clock went back: new run, clearing ores and package.')
            self.tracked = {t: [] for t in ore_types}
            self.pending = {}
            self.pkg_samples = []
            self.pkg_pos = None
            self.pkg_px = None
            self.ebot_at_arm = False
            self.package_lifted = False
        self.last_stamp_s = stamp_s

        now = time.monotonic()
        self.frame_no += 1
        frame = self.cv_image.copy()
        cands = find_candidates(frame)
        self._frame_cands = cands

        # camera optical frame -> base_link (static chain; raises until the tf tree has filled in)
        tf = None
        try:
            tf = self.tf_buffer.lookup_transform(base_frame, self.optical_frame, rclpy.time.Time())
        except Exception as e:
            if now - self.last_warn > 2.0:
                self.get_logger().warn(f'waiting for tf {base_frame} <- {self.optical_frame}: {e}')
                self.last_warn = now
        if tf is not None and self.init_deadline is None:
            self.init_deadline = now + INIT_WINDOW_S        # the naming window starts when tf is usable

        x1, y1 = int(frame.shape[1] * ROI_FRAC[0]), int(frame.shape[0] * ROI_FRAC[1])
        cv2.rectangle(frame, (x1, y1), (frame.shape[1] - 1, frame.shape[0] - 1), (255, 0, 255), 1)

        ignored = []
        for cand in cands:
            u, v = cand['centre']
            if tf is None:
                continue
            z = self.depth_at(u, v)
            if z is None:
                continue
            pos = self.pixel_to_base(u, v, z, tf)
            pos[2] += TOP_FACE_Z_CORRECTION
            if not (ORE_TOP_Z_RANGE[0] <= pos[2] <= ORE_TOP_Z_RANGE[1]
                    and ORE_X_RANGE[0] <= pos[0] <= ORE_X_RANGE[1]
                    and ORE_Y_RANGE[0] <= pos[1] <= ORE_Y_RANGE[1]):
                continue                                    # not on the conveyor: silently dropped
            col = bgr_draw_color[cand['type']]
            cv2.drawContours(frame, [cand['contour']], -1, col, 2)
            cv2.circle(frame, (u, v), 3, (0, 0, 255), -1)
            self.track(cand, pos, now)

        n_pub = self.publish_ores(frame, now)
        n_pub += self.process_package(frame, tf, now)
        cv2.putText(frame, f'Published: {n_pub}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        if now - self.last_report > 5.0:
            self.last_report = now
            self.get_logger().info(f'{n_pub} ore transform(s) published, {len(cands)} blob(s) in view')

        if SAVE_DEBUG_IMAGE and now - self.last_save > DEBUG_IMAGE_EVERY_S:
            self.last_save = now
            try:
                cv2.imwrite(DEBUG_IMAGE_PATH, frame)
            except Exception:
                pass

        if self.window_ok:
            try:
                cv2.imshow('ore detection', frame)
                cv2.waitKey(1)
            except Exception:
                self.window_ok = False                       # no display: carry on without a window

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    try:
        rclpy.spin(ore_tf_class)                                    # spining on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    if rclpy.ok():
        rclpy.shutdown()                                            # shutdown process


if __name__ == '__main__':

    main()