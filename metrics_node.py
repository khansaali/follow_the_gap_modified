import csv
import math
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class MetricsNode(Node):
    def __init__(self):
        super().__init__('metrics_node')
        self.declare_parameter('label', 'baseline')
        self.declare_parameter('track', 'levine')
        self.declare_parameter('out_dir', '/sim_ws/src/ftg_racer/results')
        self.declare_parameter('start_radius', 1.0)       # m, counts as "back at start"
        self.declare_parameter('leave_distance', 5.0)     # m, must go this far first
        self.declare_parameter('collision_range', 0.20)   # m, scan min below this = contact
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/ego_racecar/odom')
        self.run_start = time.monotonic()
        self.total_path = 0.0
        self.total_collisions = 0
        self.run_min_range = float('inf')

        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.on_odom, 10)
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.on_scan,
            qos_profile_sensor_data)

        self.start = None
        self.prev = None
        self.left_start = False
        self.wall_start = None
        self.speed_sum = 0.0
        self.n = 0
        self.path = 0.0
        self.collisions = 0
        self.in_collision = False
        self.lap_no = 0
        self.min_range = float('inf')

        out_dir = self.get_parameter('out_dir').value
        os.makedirs(out_dir, exist_ok=True)
        label = self.get_parameter('label').value
        track = self.get_parameter('track').value
        self.csv_path = os.path.join(out_dir, f'{track}_{label}.csv')
        self.file = open(self.csv_path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['lap', 'lap_time_sim_s', 'lap_time_wall_s', 'realtime_factor',
                      'avg_speed_mps', 'path_m', 'collisions', 'min_clearance_m'])
        self.get_logger().info(f'Logging to {self.csv_path}')
    def save_run_summary(self):
        out_dir = self.get_parameter('out_dir').value
        label = self.get_parameter('label').value
        track = self.get_parameter('track').value

        summary_path = os.path.join(out_dir, 'run_summary.csv')

        duration = time.monotonic() - self.run_start

        if self.path > 0.5:
            status = 'incomplete_lap'
        elif self.lap_no > 0:
            status = 'stopped_after_completed_lap'
        else:
            status = 'no_completed_lap'

        new_file = not os.path.exists(summary_path)

        with open(summary_path, 'a', newline='') as f:
            writer = csv.writer(f)

            if new_file:
                writer.writerow([
                    'label',
                    'track',
                    'completed_laps',
                    'run_duration_wall_s',
                    'total_distance_m',
                    'partial_lap_distance_m',
                    'total_collisions',
                    'run_min_lidar_range_m',
                    'status'
                ])

            writer.writerow([
                label,
                track,
                self.lap_no,
                round(duration, 2),
                round(self.total_path, 2),
                round(self.path, 2),
                self.total_collisions,
                round(self.run_min_range, 3)
                    if math.isfinite(self.run_min_range) else '',
                status
            ])

        self.file.flush()

        self.get_logger().info(
            f'Run summary saved: {summary_path} | '
            f'Laps: {self.lap_no} | '
            f'Distance: {self.total_path:.2f} m | '
            f'Status: {status}'
    )

    def on_scan(self, scan: LaserScan):

        valid = [
            r for r in scan.ranges
            if math.isfinite(r)
            and r >= scan.range_min
            and r <= scan.range_max
        ]

        if not valid:
            return

        current_min = min(valid)

        # Minimum LiDAR range during the current lap
        self.min_range = min(self.min_range, current_min)

        # Minimum LiDAR range during the entire experiment
        self.run_min_range = min(self.run_min_range, current_min)

        # Collision detection
        collision_threshold = self.get_parameter(
            'collision_range'
        ).value

        hit = current_min < collision_threshold

        # Count only when entering a collision event
        if hit and not self.in_collision:
            self.collisions += 1
            self.total_collisions += 1

        self.in_collision = hit


    def on_odom(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)

        if self.start is None:
            self.start = (x, y)
            self.prev = (x, y)
            self.wall_start = time.monotonic()
            return

        step_distance = math.hypot(x - self.prev[0], y - self.prev[1])

        self.path += step_distance
        self.total_path += step_distance
        self.prev = (x, y)
        self.speed_sum += v
        self.n += 1

        dist = math.hypot(x - self.start[0], y - self.start[1])
        if dist > self.get_parameter('leave_distance').value:
            self.left_start = True

        if self.left_start and dist < self.get_parameter('start_radius').value:
            avg_v = self.speed_sum / max(self.n, 1)
            if avg_v < 0.05:
                return                        # not really moving, ignore
            sim_t = self.path / avg_v         # distance / average speed = car time
            wall_t = time.monotonic() - self.wall_start
            self.lap_no += 1
            self.writer.writerow([self.lap_no, f'{sim_t:.2f}', f'{wall_t:.2f}',
                                  f'{sim_t / wall_t:.2f}', f'{avg_v:.2f}',
                                  f'{self.path:.1f}', self.collisions, f'{self.min_range:.2f}'])
            self.file.flush()
            self.get_logger().info(
                f'Lap {self.lap_no}: sim {sim_t:.2f}s, wall {wall_t:.2f}s '
                f'(realtime x{sim_t / wall_t:.2f}), path {self.path:.1f}m, '
                f'avg {avg_v:.2f} m/s, collisions {self.collisions}')

            self.wall_start = time.monotonic()
            self.speed_sum, self.n, self.path = 0.0, 0, 0.0
            self.collisions = 0
            self.min_range = float('inf')
            self.left_start = False

def main():
    rclpy.init()
    node = MetricsNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            'Ctrl+C received. Saving incomplete run data...'
        )

    finally:
        node.save_run_summary()
        node.file.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()


