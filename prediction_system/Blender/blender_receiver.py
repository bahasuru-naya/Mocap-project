"""
Blender MoCap Avatar for player.glb (Ready Player Me rig)
17 keypoints @ 20 Hz over UDP -> bone rotations + free root motion.
Run in Blender's Scripting workspace. Use Material Preview to see textures.
"""

import json
import os
import socket
import bpy
from mathutils import Vector, Matrix

# ---------------- Settings ----------------
GLB_PATH = r"C:\path\to\player.glb"   # skipped if the model is already in the scene
UDP_IP = "127.0.0.1"
UDP_PORT = 5052
SCALE = 5.0
X_SIGN = 1.0        # -1.0 if left and right are swapped
Y_SIGN = 1.0        # -1.0 if the avatar is upside down
DEPTH_SIGN = 1.0    # -1.0 if the avatar faces backwards
SMOOTH = 0.4        # 0 = raw, 0.9 = very smooth
BUILD_ENV = True    # floor and sun light

POINT_NAMES = {
    0: "head", 1: "left_shoulder", 2: "right_shoulder",
    3: "left_elbow", 4: "right_elbow", 5: "left_wrist", 6: "right_wrist",
    7: "left_hip", 8: "right_hip", 9: "left_knee", 10: "right_knee",
    11: "left_ankle", 12: "right_ankle", 13: "left_heel", 14: "right_heel",
    15: "left_foot_index", 16: "right_foot_index",
}

# ---------------- Socket ----------------
mocap_sock = bpy.app.driver_namespace.get("mocap_sock")
if mocap_sock is None:
    mocap_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    mocap_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mocap_sock.bind((UDP_IP, UDP_PORT))
    mocap_sock.setblocking(False)
    bpy.app.driver_namespace["mocap_sock"] = mocap_sock

# ---------------- Find or import the avatar ----------------
def short(n):
    return n.split(":")[-1]

def find_armature():
    for o in bpy.data.objects:
        if o.type == 'ARMATURE' and any(short(b.name) == "Hips" for b in o.data.bones):
            return o
    return None

arm = find_armature()
if arm is None:
    if not os.path.exists(GLB_PATH):
        raise RuntimeError("Set GLB_PATH to your player.glb, or import it via File > Import > glTF first.")
    bpy.ops.import_scene.gltf(filepath=GLB_PATH)
    arm = find_armature()
if arm is None:
    raise RuntimeError("No armature with a 'Hips' bone found.")

PB = {short(pb.name): pb for pb in arm.pose.bones}
for pb in PB.values():
    pb.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()

# ---------------- Rest data (armature space) ----------------
H = {n: pb.bone.head_local.copy() for n, pb in PB.items()}
RM = {n: pb.bone.matrix_local.copy() for n, pb in PB.items()}
RR = {n: RM[n].to_3x3() for n in PB}
PARENT = {n: (short(pb.parent.name) if pb.parent else None) for n, pb in PB.items()}

def rdir(a, b):
    return (H[b] - H[a]).normalized()

RDIR = {
    "LeftArm": rdir("LeftArm", "LeftForeArm"), "LeftForeArm": rdir("LeftForeArm", "LeftHand"),
    "RightArm": rdir("RightArm", "RightForeArm"), "RightForeArm": rdir("RightForeArm", "RightHand"),
    "LeftUpLeg": rdir("LeftUpLeg", "LeftLeg"), "LeftLeg": rdir("LeftLeg", "LeftFoot"),
    "LeftFoot": rdir("LeftFoot", "LeftToeBase"),
    "RightUpLeg": rdir("RightUpLeg", "RightLeg"), "RightLeg": rdir("RightLeg", "RightFoot"),
    "RightFoot": rdir("RightFoot", "RightToeBase"),
}

def frame(x, up):
    x = x.normalized()
    z = x.cross(up)
    if z.length < 1e-6:
        return Matrix.Identity(3)
    z.normalize()
    y = z.cross(x)
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))

pel_r = (H["LeftUpLeg"] + H["RightUpLeg"]) * 0.5
neck_r = (H["LeftArm"] + H["RightArm"]) * 0.5
if "LeftEye" in H and "RightEye" in H:
    face_r = (H["LeftEye"] + H["RightEye"]) * 0.5
else:
    face_r = H["Head"] + (H["HeadTop_End"] - H["Head"]) * 0.5
FP_INV = frame(H["LeftUpLeg"] - H["RightUpLeg"], neck_r - pel_r).transposed()
FC_INV = frame(H["LeftArm"] - H["RightArm"], neck_r - pel_r).transposed()
FH_INV = frame(H["LeftArm"] - H["RightArm"], face_r - neck_r).transposed()

def rest_limb_len():
    d = lambda a, b: (H[a] - H[b]).length
    t = 0.0
    for s in ("Left", "Right"):
        t += d(f"{s}Arm", f"{s}ForeArm") + d(f"{s}ForeArm", f"{s}Hand")
        t += d(f"{s}UpLeg", f"{s}Leg") + d(f"{s}Leg", f"{s}Foot")
    return t * 0.5

REST_LEN = rest_limb_len()
ORDER = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
         "LeftShoulder", "LeftArm", "LeftForeArm",
         "RightShoulder", "RightArm", "RightForeArm",
         "LeftUpLeg", "LeftLeg", "LeftFoot",
         "RightUpLeg", "RightLeg", "RightFoot"]
ORDER = [n for n in ORDER if n in PB]

# ---------------- Environment ----------------
if BUILD_ENV and "MoCap_Floor" not in bpy.data.objects:
    floor_z = (arm.matrix_world @ H.get("LeftToe_End", H["LeftFoot"])).z
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, floor_z))
    fl = bpy.context.active_object
    fl.name = "MoCap_Floor"
    m = bpy.data.materials.new("MoCap_Floor")
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    if b:
        b.inputs["Base Color"].default_value = (0.05, 0.055, 0.065, 1)
        b.inputs["Roughness"].default_value = 0.7
    fl.data.materials.append(m)
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 8))
    sun = bpy.context.active_object
    sun.name = "MoCap_Sun"
    sun.data.energy = 3.0
    sun.rotation_euler = (0.9, 0.2, 0.6)

# ---------------- Solver ----------------
STATE = {"k": None, "pel0": None, "smooth": {}}
MW_INV3 = arm.matrix_world.inverted().to_3x3()

def solve(P, root_pos):
    D = {}
    lh, rh = P["left_hip"], P["right_hip"]
    ls, rs = P["left_shoulder"], P["right_shoulder"]
    pel = (lh + rh) * 0.5
    neck = (ls + rs) * 0.5
    up = neck - pel

    Rp = frame(lh - rh, up) @ FP_INV
    Rc = frame(ls - rs, up) @ FC_INV
    Rh = frame(ls - rs, P["head"] - neck) @ FH_INV
    qp, qc, qh = Rp.to_quaternion(), Rc.to_quaternion(), Rh.to_quaternion()

    D["Hips"] = Rp
    D["Spine"] = qp.slerp(qc, 0.33).to_matrix()
    D["Spine1"] = qp.slerp(qc, 0.66).to_matrix()
    D["Spine2"] = Rc
    D["Neck"] = qc.slerp(qh, 0.5).to_matrix()
    D["Head"] = Rh

    def limb(bone, a, b):
        dp = D[PARENT[bone]]
        base = dp @ RDIR[bone]
        t = (P[b] - P[a])
        if t.length > 1e-6:
            sw = base.rotation_difference(t.normalized()).to_matrix()
            D[bone] = sw @ dp
        else:
            D[bone] = dp

    for S, s in (("Left", "left"), ("Right", "right")):
        D[f"{S}Shoulder"] = Rc
        limb(f"{S}Arm", f"{s}_shoulder", f"{s}_elbow")
        limb(f"{S}ForeArm", f"{s}_elbow", f"{s}_wrist")
        limb(f"{S}UpLeg", f"{s}_hip", f"{s}_knee")
        limb(f"{S}Leg", f"{s}_knee", f"{s}_ankle")
        limb(f"{S}Foot", f"{s}_ankle", f"{s}_foot_index")

    HEAD, M = {}, {}
    for n in ORDER:
        p = PARENT[n]
        if p is None or p not in M:
            hd = root_pos
        else:
            hd = HEAD[p] + D[p] @ (H[n] - H[p])
        HEAD[n] = hd
        M[n] = Matrix.Translation(hd) @ (D[n] @ RR[n]).to_4x4()
        if p is None or p not in M:
            basis = RM[n].inverted() @ M[n]
        else:
            rel = RM[p].inverted() @ RM[n]
            basis = rel.inverted() @ M[p].inverted() @ M[n]
        PB[n].matrix_basis = basis

def update_visualizer():
    latest = None
    try:
        while True:
            try:
                data, _ = mocap_sock.recvfrom(10240)
                if data:
                    latest = data
            except BlockingIOError:
                break
        if latest:
            lm = json.loads(latest.decode("utf-8"))
            if len(lm) < 17:
                return 0.01

            W = {}
            for i, name in POINT_NAMES.items():
                raw = Vector((X_SIGN * lm[i][0] * SCALE,
                              DEPTH_SIGN * lm[i][2] * SCALE,
                              Y_SIGN * lm[i][1] * SCALE))
                prev = STATE["smooth"].get(name)
                W[name] = raw if prev is None else prev.lerp(raw, 1.0 - SMOOTH)
                STATE["smooth"][name] = W[name]
            P = {n: MW_INV3 @ v for n, v in W.items()}

            if STATE["k"] is None:
                d = lambda a, b: (P[a] - P[b]).length
                dl = 0.0
                for s in ("left", "right"):
                    dl += (d(f"{s}_shoulder", f"{s}_elbow") + d(f"{s}_elbow", f"{s}_wrist")
                           + d(f"{s}_hip", f"{s}_knee") + d(f"{s}_knee", f"{s}_ankle"))
                dl *= 0.5
                if dl < 1e-6:
                    return 0.01
                STATE["k"] = REST_LEN / dl
                STATE["pel0"] = ((P["left_hip"] + P["right_hip"]) * 0.5) * STATE["k"]

            k = STATE["k"]
            P = {n: v * k for n, v in P.items()}
            pel = (P["left_hip"] + P["right_hip"]) * 0.5
            root_pos = H["Hips"] + (pel - STATE["pel0"])   # free 3-D root motion
            solve(P, root_pos)
            bpy.context.view_layer.update()
    except Exception as e:
        print(f"Update Error: {e}")
    return 0.01

prev_timer = bpy.app.driver_namespace.get("mocap_update_visualizer")
if prev_timer is not None and bpy.app.timers.is_registered(prev_timer):
    bpy.app.timers.unregister(prev_timer)
bpy.app.driver_namespace["mocap_update_visualizer"] = update_visualizer
bpy.app.timers.register(update_visualizer)
print(f"Avatar ready. Listening on UDP {UDP_IP}:{UDP_PORT}")