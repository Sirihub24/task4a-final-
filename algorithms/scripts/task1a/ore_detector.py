#!/usr/bin/env python3
"""
Task 1A / 4A - Adaptive Ore Detector (eYRC StrataCobot)

Nothing here depends on one fixed lighting setup, camera position or
resolution. Every threshold is either:
  * learned from the live image each frame (colour, brightness, saturation),
  * derived from the camera intrinsics and depth (size limits, kernel size),
  * or exposed as a ROS 2 parameter that can be changed at runtime
    (ros2 param set /ore_detector <name> <value>).

What changed compared with the fixed version:
  Colour detection   -> grey-world white balance + CLAHE, Otsu saturation
                        threshold, hue windows that follow the histogram peaks
  Detection region   -> ROI is a parameter (full frame by default); detections
                        are filtered by real size in metres, by a 3D workspace
                        and by height consistency on the conveyor
  Depth estimation   -> median of depth pixels inside the ore's contour with
                        MAD outlier rejection; depth units and range handled
  Coordinate transf. -> RGB/depth time-synchronised, distortion corrected,
                        TF looked up at image time, target frame configurable
  Ore identification -> 3D tracking in the target frame with gating, track
                        timeout, ID reuse and position smoothing
"""

import os
import itertools

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, TransformStamped

from cv_bridge import CvBridge
import message_filters

import tf2_ros
from tf2_geometry_msgs import do_transform_point


# =================================================================
# PARAMETER DEFAULTS
# Every one of these can be overridden from a launch file / YAML or
# changed live with `ros2 param set`. They are starting points and
# limits; the actual thresholds are computed from each frame.
# =================================================================

DEFAULT_PARAMS = {
    # ---- topics / frames ----------------------------------------
    'color_topic': '/camera/camera/color/image_raw',
    'depth_topic': '/camera/camera/aligned_depth_to_color/image_raw',
    'camera_info_topic': '/camera/camera/color/camera_info',
    'target_frame': 'base_link',
    'sync_slop_s': 0.05,             # max RGB/depth timestamp gap
    'process_rate_hz': 20.0,

    # ---- ores ---------------------------------------------------
    'ore_types': ['azurite', 'malachite', 'vanadinite'],
    # Nominal hue (OpenCV 0-179) of each ore. Only a seed: the real
    # hue window is re-centred on the histogram peak every frame.
    'ore_nominal_hues': [110.0, 60.0, 15.0],
    'ores_per_type': 2,

    # ---- adaptive colour ----------------------------------------
    'white_balance': True,           # balance on neutral (grey/white/black) pixels
    'wb_max_gain': 1.5,              # limit on per-channel WB gain
    'wb_neutral_percentile': 20.0,   # least-saturated % of pixels = neutral
    'use_clahe': True,               # local brightness equalisation
    'clahe_clip': 2.0,
    'saturation_floor': 40.0,        # Otsu result is clamped to
    'saturation_ceiling': 160.0,     #   [floor, ceiling]
    'value_ratio': 0.3,              # dark cut-off = ratio * median V
    'value_floor': 25.0,
    'hue_search_range': 20.0,        # how far a peak may drift from nominal
    'hue_peak_fraction': 0.15,       # window edge = where hist < frac*peak
    'hue_min_half_width': 6.0,
    'hue_max_half_width': 22.0,
    'hue_initial_half_width': 12.0,  # used until real ores have been seen
    # An ore is a small, isolated patch of colour. If more than this
    # fraction of the ring around a blob has the same colour, the blob
    # is part of a larger surface (terrain, rock) and is rejected.
    'max_surround_similarity': 0.30,
    'surround_ring_ratio': 0.35,     # ring width as a fraction of blob size
    'threshold_smoothing': 0.2,      # EMA factor for learned thresholds
    'morph_kernel_px': 0,            # 0 = scale with image resolution

    # ---- region of interest -------------------------------------
    # Fractions of the image [x_min, y_min, x_max, y_max].
    # Full frame by default; the 3D filters below reject things that
    # are not ores, so the ROI is only needed for unusual scenes.
    'roi': [0.0, 0.0, 1.0, 1.0],
    # Optional workspace box in target_frame (metres). Huge = off.
    'workspace_min': [-100.0, -100.0, -100.0],
    'workspace_max': [100.0, 100.0, 100.0],
    # Ores lie on one surface: reject detections whose height differs
    # from the median of all detections by more than this. 0 = off.
    'max_height_deviation_m': 0.08,

    # ---- shape / size -------------------------------------------
    # Real-world size of the visible ore face (metres). Pixel limits
    # are derived from these using depth and focal length, so they
    # hold at any camera height or resolution.
    'min_ore_size_m': 0.015,
    'max_ore_size_m': 0.15,
    'min_solidity': 0.45,
    'min_rectangularity': 0.35,
    'max_aspect_ratio': 3.0,

    # ---- depth --------------------------------------------------
    'depth_scale': 0.0,              # 0 = auto (uint16 mm -> m, float m)
    'min_depth_m': 0.05,
    'max_depth_m': 10.0,
    'depth_mad_k': 3.0,              # outlier rejection strength

    # ---- tracking -----------------------------------------------
    'max_match_distance_m': 0.10,    # gate for keeping the same ID
    'position_smoothing': 0.5,       # EMA weight of the new position
    'track_hold_s': 0.5,             # keep publishing after a dropout
    'track_timeout_s': 2.0,          # forget a track after this

    # ---- output -------------------------------------------------
    'save_path': '~/ros2_ws/SC#1877_task1A_detection.png',
    'show_window': True,
    'show_masks': False,
}


class Params:
    """Plain attribute container, refreshed from ROS every frame."""


class Track:

    __slots__ = ('id', 'pos', 'pixel', 'bbox', 'contour',
                 'last_seen', 'fresh')

    def __init__(self, tid, det, now):
        self.id = tid
        self.pos = det['pos'].copy()
        self.pixel = det['centre']
        self.bbox = det['bbox']
        self.contour = det['contour']
        self.last_seen = now
        self.fresh = True


class OreDetector(Node):

    def __init__(self):
        super().__init__('ore_detector')

        for name, value in DEFAULT_PARAMS.items():
            self.declare_parameter(name, value)

        P = self.read_params()

        # =========================================================
        # CAMERA
        # =========================================================

        self.bridge = CvBridge()

        self.color_image = None
        self.depth_image = None
        self.depth_dtype = None
        self.image_stamp = None
        self.camera_frame = 'camera_color_optical_frame'
        self.new_frame = False

        self.K = None
        self.D = None
        self.dist_model = ''
        self.info_size = None

        # =========================================================
        # LEARNED (ADAPTIVE) THRESHOLDS
        # =========================================================

        self.sat_thr = None
        self.val_thr = None
        self.hue_windows = {}   # ore -> [centre, half_width]

        # =========================================================
        # TF2
        # =========================================================

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # =========================================================
        # CAMERA TOPICS (time-synchronised RGB + depth)
        # =========================================================
        # Sensor-data QoS (best effort) connects to both simulated and
        # real RealSense publishers.

        self.color_sub = message_filters.Subscriber(
            self, Image, P.color_topic, qos_profile=qos_profile_sensor_data)
        self.depth_sub = message_filters.Subscriber(
            self, Image, P.depth_topic, qos_profile=qos_profile_sensor_data)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub],
            queue_size=10,
            slop=P.sync_slop_s)
        self.sync.registerCallback(self.image_callback)

        self.camera_info_sub = self.create_subscription(
            CameraInfo, P.camera_info_topic,
            self.camera_info_callback, qos_profile_sensor_data)

        # =========================================================
        # TRACKING
        # =========================================================

        self.tracks = {ore: {} for ore in P.ore_types}
        self.image_saved = False

        # =========================================================
        # PROCESSING
        # =========================================================

        self.timer = self.create_timer(
            1.0 / max(P.process_rate_hz, 1.0), self.process_frame)

        self.get_logger().info('Adaptive Ore Detector started.')

    # =============================================================
    # PARAMETERS
    # =============================================================

    def read_params(self):

        P = Params()
        for name in DEFAULT_PARAMS:
            setattr(P, name, self.get_parameter(name).value)
        return P

    # =============================================================
    # CALLBACKS
    # =============================================================

    def image_callback(self, color_msg, depth_msg):

        try:
            color = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return

        # Depth may be published at a different resolution
        if depth.shape[:2] != color.shape[:2]:
            depth = cv2.resize(
                depth, (color.shape[1], color.shape[0]),
                interpolation=cv2.INTER_NEAREST)

        self.color_image = color
        self.depth_image = depth
        self.depth_dtype = depth.dtype
        self.image_stamp = color_msg.header.stamp
        if color_msg.header.frame_id:
            self.camera_frame = color_msg.header.frame_id
        self.new_frame = True

    def camera_info_callback(self, msg):

        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.D = np.array(msg.d, dtype=np.float64)
        self.dist_model = msg.distortion_model
        self.info_size = (msg.width, msg.height)

    def intrinsics_for(self, image):
        """Intrinsics scaled to the actual image size."""

        K = self.K.copy()
        if self.info_size and self.info_size[0] > 0:
            sx = image.shape[1] / float(self.info_size[0])
            sy = image.shape[0] / float(self.info_size[1])
            K[0, :] *= sx
            K[1, :] *= sy
        return K

    # =============================================================
    # LIGHTING NORMALISATION
    # =============================================================

    def normalise_lighting(self, image, P):

        out = image

        # White balance from neutral pixels only (robot arm, trays,
        # conveyor). Averaging the whole image would be fooled by a
        # scene dominated by one colour, e.g. orange terrain.
        if P.white_balance:
            hsv0 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            s0 = hsv0[:, :, 1]
            # least-saturated pixels, but never anything clearly coloured
            s_cut = min(np.percentile(s0, P.wb_neutral_percentile),
                        2.0 * P.saturation_floor)
            neutral = ((s0 <= s_cut) &
                       (hsv0[:, :, 2] > 40) & (hsv0[:, :, 2] < 250))
            if neutral.mean() > 0.01:
                means = out[neutral].reshape(-1, 3).mean(axis=0) + 1e-6
                gains = means.mean() / means
                gains = np.clip(gains, 1.0 / P.wb_max_gain, P.wb_max_gain)
                out = np.clip(out.astype(np.float32) * gains,
                              0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)

        # CLAHE on brightness evens out shadows and reflections.
        if P.use_clahe:
            h_img, w_img = hsv.shape[:2]
            tiles = max(2, int(round(min(h_img, w_img) / 120.0)))
            clahe = cv2.createCLAHE(clipLimit=P.clahe_clip,
                                    tileGridSize=(tiles, tiles))
            hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])

        return hsv

    # =============================================================
    # ADAPTIVE THRESHOLDS
    # =============================================================

    @staticmethod
    def ema(old, new, alpha):
        return new if old is None else (1 - alpha) * old + alpha * new

    @staticmethod
    def hue_distance(h, centre):
        d = np.abs(h.astype(np.int16) - int(round(centre)) % 180)
        return np.minimum(d, 180 - d)

    def adapt_thresholds(self, hsv, P):

        h, s, v = cv2.split(hsv)
        alpha = P.threshold_smoothing

        # ---- saturation: Otsu splits neutral surfaces vs colour ----
        otsu, _ = cv2.threshold(
            s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sat = float(np.clip(otsu, P.saturation_floor, P.saturation_ceiling))
        self.sat_thr = self.ema(self.sat_thr, sat, alpha)

        # ---- brightness: relative to the scene, not absolute ------
        val = max(P.value_floor, P.value_ratio * float(np.median(v)))
        self.val_thr = self.ema(self.val_thr, val, alpha)

        for ore, c0 in zip(P.ore_types, P.ore_nominal_hues):
            if ore not in self.hue_windows:
                self.hue_windows[ore] = [c0, P.hue_initial_half_width]

    def adapt_hues(self, hsv, roi, confirmed, P):
        """
        Re-centre each hue window on the pixels of ores that were
        actually confirmed this frame (passed shape, size, depth,
        isolation and height checks). Learning from the whole image
        would let a large background colour pull the window away.
        """

        h, s, v = cv2.split(hsv)
        alpha = P.threshold_smoothing
        nominal = dict(zip(P.ore_types, P.ore_nominal_hues))

        for ore, dets in confirmed.items():

            # Missing ores -> search mode: widen the window gradually
            # so a shifted colour (lighting change) can be re-acquired.
            # The isolation/size/height checks still guard false hits.
            if len(dets) < P.ores_per_type:
                c, w = self.hue_windows[ore]
                self.hue_windows[ore][1] = min(P.hue_max_half_width,
                                               w + 1.0)
            if not dets:
                continue

            mask = np.zeros(h.shape, np.uint8)
            for d in dets:
                cv2.drawContours(mask, [d['contour'] - [roi[0], roi[1]]],
                                 -1, 255, -1)
            sel = (mask > 0) & (s >= self.sat_thr) & (v >= self.val_thr)
            if sel.sum() < 10:
                continue

            hist = np.bincount(h[sel].ravel(), minlength=180)[:180]
            hist = hist.astype(np.float32)
            peak = int(np.argmax(hist))

            # never drift further than hue_search_range from nominal
            drift = ((peak - nominal[ore] + 90) % 180) - 90
            if abs(drift) > P.hue_search_range:
                continue

            edge = P.hue_peak_fraction * hist[peak]
            reach = []
            for step in (-1, 1):
                n = 0
                while (n < P.hue_max_half_width and
                       hist[(peak + step * (n + 1)) % 180] > edge):
                    n += 1
                reach.append(n)
            half = float(np.clip(max(reach) + 3,
                                 P.hue_min_half_width,
                                 P.hue_max_half_width))

            old_c, old_w = self.hue_windows[ore]
            diff = ((peak - old_c + 90) % 180) - 90
            self.hue_windows[ore] = [(old_c + alpha * diff) % 180,
                                     self.ema(old_w, half, alpha)]

        # ---- keep windows of different ores from overlapping ------
        ores = list(self.hue_windows)
        for a, b in itertools.combinations(ores, 2):
            ca, wa = self.hue_windows[a]
            cb, wb = self.hue_windows[b]
            d = abs(ca - cb)
            d = min(d, 180 - d)
            if wa + wb > d:
                scale = d / (wa + wb)
                self.hue_windows[a][1] = wa * scale
                self.hue_windows[b][1] = wb * scale

    # =============================================================
    # COLOUR MASKS
    # =============================================================

    def create_masks(self, hsv, P):

        h, s, v = cv2.split(hsv)
        base = (s >= self.sat_thr) & (v >= self.val_thr)

        ksize = P.morph_kernel_px
        if ksize <= 0:
            ksize = max(3, int(round(min(hsv.shape[:2]) / 120.0)))
        ksize |= 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (ksize, ksize))

        masks = {}
        for ore, (centre, half) in self.hue_windows.items():
            m = (base & (self.hue_distance(h, centre) <= half))
            m = m.astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
            masks[ore] = m
        return masks

    # =============================================================
    # DETECTION REGION
    # =============================================================

    def get_roi(self, image, P):

        h, w = image.shape[:2]
        fx1, fy1, fx2, fy2 = [float(np.clip(f, 0, 1)) for f in P.roi]
        x1, x2 = int(w * min(fx1, fx2)), int(w * max(fx1, fx2))
        y1, y2 = int(h * min(fy1, fy2)), int(h * max(fy1, fy2))
        if x2 - x1 < 10 or y2 - y1 < 10:
            return (0, 0, w, h)
        return (x1, y1, x2, y2)

    # =============================================================
    # DEPTH
    # =============================================================

    def depth_scale(self, P):

        if P.depth_scale > 0:
            return P.depth_scale
        return 0.001 if self.depth_dtype == np.uint16 else 1.0

    def robust_depth(self, values, P):

        values = values.astype(np.float32).ravel() * self.depth_scale(P)
        values = values[np.isfinite(values)]
        values = values[(values >= P.min_depth_m) &
                        (values <= P.max_depth_m)]
        if len(values) == 0:
            return None

        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med))) * 1.4826
        if mad > 0:
            keep = np.abs(values - med) <= P.depth_mad_k * mad
            if keep.any():
                med = float(np.median(values[keep]))
        return med

    def contour_depth(self, contour_full, P):
        """Median depth over the ore's top face (eroded contour)."""

        x, y, w, h = cv2.boundingRect(contour_full)
        local = np.zeros((h, w), np.uint8)
        cv2.drawContours(local, [(contour_full - [x, y]).astype(np.int32)],
                         -1, 255, -1)

        erode = max(1, int(0.15 * min(w, h))) | 1
        eroded = cv2.erode(local, np.ones((erode, erode), np.uint8))
        if cv2.countNonZero(eroded) >= 5:
            local = eroded

        window = self.depth_image[y:y + h, x:x + w]
        return self.robust_depth(window[local > 0], P)

    # =============================================================
    # PIXEL -> 3D (distortion aware)
    # =============================================================

    def pixel_to_3d(self, u, v, depth, K):

        if (self.dist_model in ('plumb_bob', 'rational_polynomial')
                and self.D is not None and np.any(self.D != 0)):
            pt = np.array([[[u, v]]], dtype=np.float64)
            xn, yn = cv2.undistortPoints(pt, K, self.D)[0, 0]
        else:
            xn = (u - K[0, 2]) / K[0, 0]
            yn = (v - K[1, 2]) / K[1, 1]

        point = PointStamped()
        point.header.frame_id = self.camera_frame
        point.header.stamp = self.image_stamp
        point.point.x = float(xn * depth)
        point.point.y = float(yn * depth)
        point.point.z = float(depth)
        return point

    # =============================================================
    # CAMERA -> TARGET FRAME
    # =============================================================

    def lookup_camera_transform(self, P):
        """One TF lookup per frame, at the image's own timestamp."""

        try:
            return self.tf_buffer.lookup_transform(
                P.target_frame, self.camera_frame,
                Time.from_msg(self.image_stamp),
                timeout=Duration(seconds=0.05))
        except Exception:
            pass

        try:  # fall back to the latest available transform
            return self.tf_buffer.lookup_transform(
                P.target_frame, self.camera_frame, Time(),
                timeout=Duration(seconds=0.1))
        except Exception as e:
            self.get_logger().warn(f'TF transform failed: {e}',
                                   throttle_duration_sec=2.0)
            return None

    # =============================================================
    # ISOLATION CHECK
    # =============================================================

    def surround_similarity(self, contour, hsv, ore, rw, rh, P):
        """Fraction of a ring around the blob that has the ore's colour
        family (similar hue AND saturated). Ores on a conveyor/tray sit
        on a neutral or differently coloured surface -> close to 0.
        A coloured spot on terrain or a rock -> high."""

        ring_w = max(3, int(P.surround_ring_ratio * min(rw, rh)))
        x, y, w, h = cv2.boundingRect(contour)
        H, W = hsv.shape[:2]
        x0, y0 = max(0, x - ring_w), max(0, y - ring_w)
        x1, y1 = min(W, x + w + ring_w), min(H, y + h + ring_w)

        inner = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(inner, [contour - [x0, y0]], -1, 255, -1)
        k = 2 * ring_w + 1
        outer = cv2.dilate(inner, np.ones((k, k), np.uint8))
        ring = (outer > 0) & (inner == 0)
        if ring.sum() == 0:
            return 0.0

        patch = hsv[y0:y1, x0:x1]
        centre, half = self.hue_windows[ore]
        # wider hue tolerance than the mask: brownish/darker shades of
        # the same colour should also count as "same surface"
        similar = ((self.hue_distance(patch[:, :, 0], centre) <= 2 * half) &
                   (patch[:, :, 1] >= 0.5 * self.sat_thr) &
                   (patch[:, :, 2] >= self.val_thr))
        return float(similar[ring].mean())

    # =============================================================
    # FIND VALID ORE CANDIDATES
    # =============================================================

    def find_candidates(self, mask, hsv, ore, roi, K, transform, P):

        x_off, y_off = roi[0], roi[1]
        fx = K[0, 0]

        # Smallest possible ore in pixels (largest depth) - used only
        # to skip noise specks before any depth lookup.
        min_px = (P.min_ore_size_m * fx / P.max_depth_m) ** 2 * 0.5

        roi_mask = mask[roi[1]:roi[3], roi[0]:roi[2]]
        contours, _ = cv2.findContours(
            roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []

        for contour in contours:

            area = cv2.contourArea(contour)
            if area < max(min_px, 4):
                continue

            # ---- rotation-invariant shape checks -----------------
            (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(contour)
            if rw < 2 or rh < 2:
                continue

            if max(rw, rh) / min(rw, rh) > P.max_aspect_ratio:
                continue

            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area <= 0 or area / hull_area < P.min_solidity:
                continue

            if area / (rw * rh) < P.min_rectangularity:
                continue

            # ---- isolation: ore must not be part of a bigger patch
            #      of the same colour (terrain, rocks) ---------------
            similarity = self.surround_similarity(contour, hsv, ore, rw, rh, P)
            if similarity > P.max_surround_similarity:
                continue

            contour_full = (contour + np.array([[[x_off, y_off]]])).astype(np.int32)

            # ---- depth from the ore face -------------------------
            depth = self.contour_depth(contour_full, P)
            if depth is None:
                continue

            # ---- real-world size check ---------------------------
            size_m = np.sqrt(rw * rh) * depth / fx
            if not (P.min_ore_size_m <= size_m <= P.max_ore_size_m):
                continue

            # Geometric centre of the rotated box: stable even when
            # the mask only catches part of the top face.
            u = int(round(rcx + x_off))
            v = int(round(rcy + y_off))

            point_cam = self.pixel_to_3d(u, v, depth, K)
            point_tgt = do_transform_point(point_cam, transform)
            pos = np.array([point_tgt.point.x,
                            point_tgt.point.y,
                            point_tgt.point.z])

            # ---- optional workspace box --------------------------
            if (np.any(pos < np.array(P.workspace_min)) or
                    np.any(pos > np.array(P.workspace_max))):
                continue

            bx, by, bw, bh = cv2.boundingRect(contour_full)

            candidates.append({
                'contour': contour_full,
                'bbox': (bx, by, bw, bh),
                'centre': (u, v),
                'pos': pos,
                'size_m': size_m,
                'score': (size_m ** 2 * (area / hull_area) *
                          (1.0 - similarity)),
            })

        candidates.sort(key=lambda c: c['score'], reverse=True)
        return candidates

    # =============================================================
    # HEIGHT CONSISTENCY (all ores sit on the same surface)
    # =============================================================

    def filter_by_height(self, per_type, P):

        if P.max_height_deviation_m <= 0:
            return per_type

        zs = [c['pos'][2] for cands in per_type.values()
              for c in cands[:P.ores_per_type]]
        if len(zs) < 3:
            return per_type

        z_ref = float(np.median(zs))
        return {
            ore: [c for c in cands
                  if abs(c['pos'][2] - z_ref) <= P.max_height_deviation_m]
            for ore, cands in per_type.items()
        }

    # =============================================================
    # TRACKING / ID ASSIGNMENT
    # =============================================================

    def update_tracks(self, ore, detections, now, P):

        n_ids = P.ores_per_type
        tracks = self.tracks.setdefault(ore, {})
        detections = detections[:n_ids]
        gate = P.max_match_distance_m

        # ---- forget tracks that have been gone too long ----------
        for tid in list(tracks):
            tracks[tid].fresh = False
            if now - tracks[tid].last_seen > P.track_timeout_s:
                del tracks[tid]

        # ---- optimal gated assignment (tiny N -> brute force) ----
        tids = list(tracks)
        assignment = [None] * len(detections)

        if tids and detections:
            best_cost = float('inf')
            options = tids + [None] * len(detections)
            for perm in set(itertools.permutations(options,
                                                   len(detections))):
                cost = 0.0
                for det, tid in zip(detections, perm):
                    if tid is None:
                        cost += gate
                    else:
                        d = np.linalg.norm(det['pos'] - tracks[tid].pos)
                        cost += d if d <= gate else float('inf')
                if cost < best_cost:
                    best_cost, assignment = cost, list(perm)

        # ---- update matched tracks (smoothed) --------------------
        alpha = P.position_smoothing
        unmatched = []
        for det, tid in zip(detections, assignment):
            if tid is None:
                unmatched.append(det)
                continue
            t = tracks[tid]
            t.pos = (1 - alpha) * t.pos + alpha * det['pos']
            t.pixel, t.bbox, t.contour = (det['centre'], det['bbox'],
                                          det['contour'])
            t.last_seen, t.fresh = now, True

        # ---- new detections: free IDs first, left-to-right -------
        unmatched.sort(key=lambda d: d['centre'][0])
        free = [i for i in range(1, n_ids + 1) if i not in tracks]

        for det in unmatched:
            if free:
                tid = free.pop(0)
            else:
                # All IDs taken: an ore jumped beyond the gate.
                # Reassign the nearest track not seen this frame.
                stale = [t for t in tracks.values() if not t.fresh]
                if not stale:
                    continue
                tid = min(stale, key=lambda t: np.linalg.norm(
                    t.pos - det['pos'])).id
            tracks[tid] = Track(tid, det, now)

        return tracks

    # =============================================================
    # PUBLISH ORE TF
    # =============================================================

    def publish_tf(self, frame_name, pos, P):

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = P.target_frame
        t.child_frame_id = frame_name
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    # =============================================================
    # PROCESS FRAME
    # =============================================================

    def process_frame(self):

        if (not self.new_frame or self.color_image is None or
                self.depth_image is None or self.K is None):
            return
        self.new_frame = False

        P = self.read_params()
        now = self.get_clock().now().nanoseconds * 1e-9

        frame = self.color_image.copy()
        K = self.intrinsics_for(frame)
        roi = self.get_roi(frame, P)

        transform = self.lookup_camera_transform(P)
        if transform is None:
            return

        # ---- adaptive colour segmentation -----------------------
        roi_img = frame[roi[1]:roi[3], roi[0]:roi[2]]
        hsv_roi = self.normalise_lighting(roi_img, P)

        self.adapt_thresholds(hsv_roi, P)

        masks_roi = self.create_masks(hsv_roi, P)
        masks = {}
        for ore, m in masks_roi.items():
            full = np.zeros(frame.shape[:2], np.uint8)
            full[roi[1]:roi[3], roi[0]:roi[2]] = m
            masks[ore] = full

        # ---- candidates -----------------------------------------
        per_type = {
            ore: self.find_candidates(masks[ore], hsv_roi, ore, roi, K,
                                      transform, P)
            for ore in P.ore_types if ore in masks
        }
        per_type = self.filter_by_height(per_type, P)
        self.adapt_hues(hsv_roi, roi,
                        {o: c[:P.ores_per_type] for o, c in per_type.items()},
                        P)

        # ---- track, publish, draw -------------------------------
        detected = 0
        expected = len(P.ore_types) * P.ores_per_type

        if roi != (0, 0, frame.shape[1], frame.shape[0]):
            cv2.rectangle(frame, roi[:2], roi[2:], (255, 0, 255), 1)

        for ore, cands in per_type.items():

            tracks = self.update_tracks(ore, cands, now, P)

            for tid, t in sorted(tracks.items()):

                age = now - t.last_seen
                if not t.fresh and age > P.track_hold_s:
                    continue

                frame_name = f'{ore}_ore_{tid}'
                self.publish_tf(frame_name, t.pos, P)

                if t.fresh:
                    detected += 1
                    colour = (0, 255, 0)
                else:
                    colour = (0, 200, 255)   # held through a dropout

                x, y, w, h = t.bbox
                cv2.drawContours(frame, [t.contour], -1, colour, 2)
                cv2.rectangle(frame, (x, y), (x + w, y + h),
                              (255, 255, 255), 1)
                cv2.circle(frame, t.pixel, 4, (0, 0, 255), -1)
                (tw, _), _ = cv2.getTextSize(
                    frame_name, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
                tx = int(np.clip(x, 0, frame.shape[1] - tw - 2))
                cv2.putText(frame, frame_name, (tx, max(20, y - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (255, 255, 255), 2, cv2.LINE_AA)

        # ---- status + learned thresholds ------------------------
        cv2.putText(frame, f'Detections: {detected}/{expected}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)

        info = f'S>{self.sat_thr:.0f} V>{self.val_thr:.0f}  ' + '  '.join(
            f'{o[:3]}:H{c:.0f}+-{w:.0f}'
            for o, (c, w) in self.hue_windows.items())
        cv2.putText(frame, info, (10, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # ---- save first complete detection ----------------------
        if detected == expected and not self.image_saved:
            save_path = os.path.expanduser(P.save_path)
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            if cv2.imwrite(save_path, frame):
                self.image_saved = True
                self.get_logger().info(f'Detection image saved: {save_path}')
            else:
                self.get_logger().error('Failed to save detection image.')

        # ---- display --------------------------------------------
        if P.show_window:
            cv2.imshow('Task 1A - Ore Detection', frame)
            if P.show_masks:
                cv2.imshow('Masks', np.hstack(list(masks.values())))
            cv2.waitKey(1)


# =================================================================
# MAIN
# =================================================================

def main(args=None):

    rclpy.init(args=args)
    node = OreDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()