"""Covariances and twist of the odometry inputs/outputs, first 60000 messages of each topic subset."""
import sys, collections, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
for bag in sys.argv[1:]:
    r=rosbag2_py.SequentialReader(); r.open(rosbag2_py.StorageOptions(uri=bag,storage_id="mcap"),rosbag2_py.ConverterOptions("","")); ty={t.name:t.type for t in r.get_all_topics_and_types()}
    W=["/odometry/filtered","/laser_odom","/laser_odom_cov","/imu/data_raw"]; r.set_filter(rosbag2_py.StorageFilter(topics=W)); C={w:get_message(ty[w]) for w in W}; D=collections.defaultdict(list)
    while r.has_next():
        t,b,_=r.read_next(); m=deserialize_message(b,C[t])
        if t=="/imu/data_raw": D[t].append((m.orientation_covariance[8],m.angular_velocity_covariance[8],m.linear_acceleration_covariance[0]))
        else: p,w=m.pose.covariance,m.twist.covariance; D[t].append((p[0],p[7],p[35],w[0],w[7],w[35]))
    print("==",bag.split("/")[-1])
    for k,v in D.items(): v=np.array(v); print(k,"cols",("ori_yaw","gyro_z","acc_x") if "imu" in k else ("x","y","yaw","vx","vy","wz")); print("   p5 ",np.percentile(v,5,axis=0)); print("   med",np.median(v,axis=0)); print("   p95",np.percentile(v,95,axis=0))
