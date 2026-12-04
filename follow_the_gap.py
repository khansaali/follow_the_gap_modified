"""Follow the Gap for the F1TENTH simulator (ROS 2).

Two modes (parameter `mode`):
  classic    bubble around the closest point, then aim into the widest gap (the textbook algorithm)
  disparity  upgrade: widen every obstacle edge by the car's half width, aim at the deepest direction,
             and with `prefer` = 1 (left) or -1 (right) choose the preferred side whenever several
             directions are almost equally deep (for example at a junction)

Subscribes to /scan, publishes /drive.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped



def preprocess(ranges, angle_min, angle_inc, fov_deg, max_range, smooth):
    r = np.asarray(ranges, dtype=float)
    r[~np.isfinite(r)] = max_range
    r = np.clip(r, 0.0, max_range)
    ang = angle_min + np.arange(len(r)) * angle_inc
    keep = np.abs(ang) <= math.radians(fov_deg) / 2.0
    r, ang = r[keep], ang[keep]
    if smooth > 1:
        r = np.convolve(np.pad(r, smooth // 2, mode='edge'), np.ones(smooth) / smooth, mode='valid')
    return r, ang


def target_classic(r, inc, bubble, free_th, depth_power):
    """Classic Follow the Gap: bubble around the closest point, then the widest gap."""
    i_min = int(np.argmin(r))
    half = int(math.atan2(bubble, max(r[i_min], 0.05)) / inc)
    r2 = r.copy()
    r2[max(0, i_min - half): i_min + half + 1] = 0.0

    free = r2 > free_th
    best_start, best_len, start = 0, 0, None
    for i, f in enumerate(np.append(free, False)):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start > best_len:
                best_start, best_len = start, i - start
            start = None
    if best_len == 0:
        return int(np.argmax(r))                       # nothing free: head for the deepest beam
    seg = r2[best_start: best_start + best_len]
    w = seg ** depth_power
    return best_start + int(round(float(np.sum(w * np.arange(best_len)) / np.sum(w))))


def target_disparity(r, inc, half_width, threshold, prefer=0, deep_frac=0.8, min_run=8):
    """Follow the Gap with a disparity extender: widen every obstacle edge by the car's half width."""
    r2 = r.copy()
    diff = np.diff(r)
    for i in np.where(np.abs(diff) > threshold)[0]:
        if diff[i] > 0:                                # near beam i, far beam i+1: extend to higher index
            near = r[i]
            ext = int(math.ceil(math.atan2(half_width, max(near, 0.05)) / inc))
            r2[i + 1: i + 1 + ext] = np.minimum(r2[i + 1: i + 1 + ext], near)
        else:                                          # far beam i, near beam i+1: extend to lower index
            near = r[i + 1]
            ext = int(math.ceil(math.atan2(half_width, max(near, 0.05)) / inc))
            r2[max(0, i + 1 - ext): i + 1] = np.minimum(r2[max(0, i + 1 - ext): i + 1], near)
    if prefer == 0:
        top = np.where(r2 >= 0.98 * r2.max())[0]       # middle of the deepest plateau
        return int(top[len(top) // 2])
    # route preference: among all directions that are almost as deep as the deepest one,
    # pick the run on the preferred side (prefer = +1 left, -1 right)
    deep = r2 >= deep_frac * r2.max()
    runs, start = [], None
    for i, f in enumerate(np.append(deep, False)):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i - 1))
            start = None
    runs = [rn for rn in runs if rn[1] - rn[0] + 1 >= min_run] or runs
    run = max(runs, key=lambda rn: prefer * (rn[0] + rn[1]))            # the most left (or right) run
    return (run[0] + run[1]) // 2


def ftg_command(ranges, angle_min, angle_inc, state, mode='classic', fov_deg=180.0, max_range=4.0,
                smooth=5, bubble=0.45, free_th=1.0, depth_power=2.0, half_width=0.22,
                disparity=0.5, prefer=0, deep_frac=0.8, min_run=8, gain=1.0, steer_alpha=0.7,
                max_steer=0.4189,
                speed=2.0, min_speed=0.8, front_gain=0.6, corner_slow=0.5):
    """Returns (steering angle, speed). `state` is a dict that keeps the smoothed steering."""
    r, ang = preprocess(ranges, angle_min, angle_inc, fov_deg, max_range, smooth)
    if mode == 'disparity':
        idx = target_disparity(r, angle_inc, half_width, disparity, prefer, deep_frac, min_run)
    else:
        idx = target_classic(r, angle_inc, bubble, free_th, depth_power)
    steer = float(np.clip(gain * ang[idx], -max_steer, max_steer))
    a = steer_alpha
    steer = a * steer + (1.0 - a) * state.get('steer', 0.0)
    state['steer'] = steer
    front = r[np.abs(ang) <= math.radians(10.0)].min()
    v = float(np.clip(front_gain * front * speed / 2.0, min_speed, speed))
    v = max(min_speed, v * (1.0 - corner_slow * abs(steer) / max_steer))
    return steer, v


class FollowTheGapNode(Node):
    DEFAULTS = dict(
        mode='disparity', fov_deg=180.0, max_range=4.0, smooth=5,
        bubble=0.45, free_th=1.0, depth_power=2.0,                  # classic mode
        half_width=0.22, disparity=0.5, prefer=1, deep_frac=0.6, min_run=8,   # disparity mode
        gain=1.0, steer_alpha=0.7, speed=2.0, min_speed=0.8, front_gain=0.6, corner_slow=0.5)

    def __init__(self):
        super().__init__('follow_the_gap')
        for key, value in self.DEFAULTS.items():
            self.declare_parameter(key, value)
        self.declare_parameter('max_steering_angle', 0.4189)
        self.declare_parameter('scan_topic', '/scan')
        self.state = {}
        self.count = 0
        self.create_subscription(LaserScan, self.get_parameter('scan_topic').value,
                                 self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)

    def on_scan(self, scan: LaserScan):
        p = {key: self.get_parameter(key).value for key in self.DEFAULTS}
        steer, speed = ftg_command(
            scan.ranges, scan.angle_min, scan.angle_increment, self.state,
            max_steer=self.get_parameter('max_steering_angle').value, **p)

        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steer)
        self.pub.publish(msg)

        self.count += 1
        if self.count % 25 == 0:
            self.get_logger().info(f'steer {steer:5.2f}  speed {speed:4.2f}')


def main(args=None):
    rclpy.init(args=args)
    node = FollowTheGapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
