"""udp_live_p3.py unchanged and started by hand (CONFIG is used), with --pose-source reading the relays on 15051 (map) and 15052 (odom), not the field ports."""
import sys
sys.path.insert(0, "/home/nam/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC")
import field_common
field_common.RELAY_PORTS.update({"map": 15051, "odom": 15052})
import udp_live_p3
if __name__ == "__main__":
    raise SystemExit(udp_live_p3.main(by_hand=True))
