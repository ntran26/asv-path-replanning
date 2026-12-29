"""Reads one bag (mcap) into <out>.npz: raw ROS yaw, header and receive times.  Usage: extract.py BAG OUT"""
import sys, json, math, collections, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
bag, out = sys.argv[1:3]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
want = ["/odometry/filtered", "/map_odom", "/laser_odom", "/laser_odom_cov", "/imu/data_raw", "/scan", "/tf", "/tf_static", "/Robot_Euler_Orientation", "/pose", "/rosout"]
want = [w for w in want if w in types]
r.set_filter(rosbag2_py.StorageFilter(topics=want))
cls = {w: get_message(types[w]) for w in want}
st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
yaw = lambda q: math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
D = collections.defaultdict(list); info = {"types": types, "frames": {}, "static": [], "nodes": collections.Counter(), "log": []}; seen = collections.Counter(); scanmeta = None
while r.has_next():
    topic, raw, t = r.read_next(); t *= 1e-9; m = deserialize_message(raw, cls[topic])
    if topic in ("/odometry/filtered", "/map_odom", "/laser_odom", "/laser_odom_cov"):
        p, q, w = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
        D[topic].append((st(m.header), t, p.x, p.y, yaw(q), w.linear.x, w.linear.y, w.angular.z)); info["frames"][topic] = [m.header.frame_id, m.child_frame_id]
    elif topic == "/pose":
        p = m.pose.pose; D[topic].append((st(m.header), t, p.position.x, p.position.y, yaw(p.orientation))); info["frames"][topic] = [m.header.frame_id]
    elif topic == "/imu/data_raw":
        D[topic].append((st(m.header), t, m.angular_velocity.z, yaw(m.orientation), m.linear_acceleration.x)); info["frames"][topic] = [m.header.frame_id]
    elif topic == "/Robot_Euler_Orientation": D[topic].append((t, m.x, m.y, m.z))
    elif topic == "/scan":
        D[topic].append((st(m.header), t)); D["ranges"].append(np.asarray(m.ranges, np.float32))
        scanmeta = [m.angle_min, m.angle_increment, m.range_min, m.range_max, m.scan_time, m.time_increment, len(m.ranges)]; info["frames"][topic] = [m.header.frame_id]
    elif topic in ("/tf", "/tf_static"):
        for x in m.transforms:
            k = f"{x.header.frame_id}->{x.child_frame_id}"; T, q = x.transform.translation, x.transform.rotation; seen[k] += 1
            row = (st(x.header), t, T.x, T.y, yaw(q))
            if topic == "/tf_static": info["static"].append([k, T.x, T.y, T.z, yaw(q), q.x, q.y, q.z, q.w])
            else: D["tf " + k].append(row)
    elif topic == "/rosout":
        info["nodes"][m.name] += 1
        if m.level >= 30 or any(w in m.msg.lower() for w in ("reset", "set_pose", "initial", "publish", "relocal")):
            if len(info["log"]) < 4000: info["log"].append([t, m.name, m.level, m.msg[:240]])
info["scan_meta"] = scanmeta; info["tf_counts"] = dict(seen); info["nodes"] = dict(info["nodes"])
n = max((len(a) for a in D["ranges"]), default=0)
if D["ranges"]:
    D["ranges"] = [np.pad(a, (0, n - len(a)), constant_values=np.nan) for a in D["ranges"]]
np.savez(out + ".npz", **{k: np.asarray(v) for k, v in D.items()}); json.dump(info, open(out + ".json", "w"), indent=1)
print(bag, {k: len(v) for k, v in D.items()})
