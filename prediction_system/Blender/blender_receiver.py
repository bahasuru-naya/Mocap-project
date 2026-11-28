"""
Blender 3-D MoCap Receiver Script (17 Keypoints @ 20 Hz over UDP)
==================================================================
Paste and run this script inside Blender's Scripting workspace.
Enable "Send Data to Blender" in the AI MoCap prediction dashboard to stream
live 17-joint 3-D poses to 127.0.0.1:5052 at 20 Hz.
"""

import json
import socket
import bpy

# Settings
UDP_IP = "127.0.0.1"
UDP_PORT = 5052
SCALE = 5.0

# 17 predicted body keypoints matching prediction_system (cv_0 .. cv_16)
POINT_NAMES = {
    0: "head",
    1: "left_shoulder",
    2: "right_shoulder",
    3: "left_elbow",
    4: "right_elbow",
    5: "left_wrist",
    6: "right_wrist",
    7: "left_hip",
    8: "right_hip",
    9: "left_knee",
    10: "right_knee",
    11: "left_ankle",
    12: "right_ankle",
    13: "left_heel",
    14: "right_heel",
    15: "left_foot_index",
    16: "right_foot_index",
}

# 1. Setup Socket (reuses existing socket across script re-runs in Blender)
mocap_sock = bpy.app.driver_namespace.get("mocap_sock")
if mocap_sock is None:
    mocap_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    mocap_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mocap_sock.bind((UDP_IP, UDP_PORT))
    mocap_sock.setblocking(False)
    bpy.app.driver_namespace["mocap_sock"] = mocap_sock

# 2. Create or Get Collection
coll_name = "MediaPipe_Points"
if coll_name not in bpy.data.collections:
    mocap_coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(mocap_coll)
else:
    mocap_coll = bpy.data.collections[coll_name]

# 3. Create Named Points
for i, name in POINT_NAMES.items():
    obj_name = f"MP_{name}"
    if obj_name not in bpy.data.objects:
        empty = bpy.data.objects.new(obj_name, None)
        empty.empty_display_type = 'SPHERE'
        empty.empty_display_size = 0.1
        mocap_coll.objects.link(empty)


def update_visualizer():
    latest_data = None
    try:
        # Drain queued UDP packets so Blender always renders the latest 20 Hz frame
        while True:
            try:
                data, _ = mocap_sock.recvfrom(10240)
                if data:
                    latest_data = data
            except BlockingIOError:
                break

        if latest_data:
            lm_list = json.loads(latest_data.decode("utf-8"))
            for i, name in POINT_NAMES.items():
                obj = bpy.data.objects.get(f"MP_{name}")
                if obj and i < len(lm_list):
                    obj.location = (
                        lm_list[i][0] * SCALE,
                        lm_list[i][2] * SCALE,
                        lm_list[i][1] * SCALE,
                    )
            bpy.context.view_layer.update()
    except Exception as e:
        print(f"Update Error: {e}")

    return 0.01


# Unregister previous timer if re-running script, then register cleanly
prev_timer = bpy.app.driver_namespace.get("mocap_update_visualizer")
if prev_timer is not None and bpy.app.timers.is_registered(prev_timer):
    bpy.app.timers.unregister(prev_timer)

bpy.app.driver_namespace["mocap_update_visualizer"] = update_visualizer
bpy.app.timers.register(update_visualizer)
print("Mocap Visualizer Started! Listening on UDP {}:{}".format(UDP_IP, UDP_PORT))
