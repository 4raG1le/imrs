"""
Симуляция: манипулятор Koch на рельсе по очереди открывает ящики шкафа.
Ящики расположены по горизонтали (ось Y), у каждого свой ArUco-маркер.

Камера — выше руки, едет с рельсой (позиция от rail_base), ориентация
задаётся ОДИН РАЗ в XML через xyaxes (look_at на шкаф).

Оценка ручки — через ArUco ТОЙ ЖЕ ЦЕПОЧКОЙ, что в рабочем однодверном коде:
  solvePnP -> поза маркера в камере
  ARUCO_WORLD_R / ARUCO_WORLD_POS_BY_ID[mid] -> поза маркера в мире
  R_w_cam = R_w_tag @ R_cam_tag.T,  t_w_cam = t_w_tag - R_w_cam @ t_cam_tag
  handle_cam = t_cam_tag + R_cam_tag @ handle_local
  handle_world = t_w_cam + R_w_cam @ handle_cam

Миссия: открыть ящики 0 → 1 → 2 (слева направо), затем 2 → 1 → 0
(справа налево). Если маркер не найден или оценка плохая (> 15 мм),
используется fallback на истинную ручку (как в рабочем коде).

КЛЮЧЕВОЕ:
  * В PULL интерполируется EE-позиция через IK (Y и Z фиксированы,
    меняется только X).
  * В ik_wrap — БЕЗ штрафа по Y.
  * grasp_hold_q = data.qpos[arm] — фактическое положение в момент старта
    GRASP.
  * УГОЛ КЛЕШНИ ФИКСИРУЕТСЯ на момент успешного захвата
    (grasp_hold_grip_locked = grip_now + GRASP_SQUEEZE) и подаётся как
    ctrl во время PULL и HOLD_OPEN.
  * Рельса жёстко держится через position-привод (RAIL_KP=20000,
    RAIL_KV=800, forcerange ±500, frictionloss=20, damping=30).
  * Плавное отпускание: HOLD_OPEN → RELEASE_OPEN (клешня открывается,
    рука на pull_q) → RETURN.
  * В RETURN РУКА НЕ ПОВОРАЧИВАЕТСЯ К ЦЕНТРУ: arm_target = pull_q
    (поза остаётся той же), просто рельса едет к следующему ящику.
    Никакого ik_wrap в RETURN.
  * В MOVE_RAIL rail_cmd СБРАСЫВАЕТСЯ на текущее положение рельсы.
  * DRAWER_RANGE=0.09 (90 мм), BASE_SHIFT_X=+0.05 (база дальше от шкафа,
    рука вытягивается сильнее, pitch не упирается в максимум).

Запуск:
    MUJOCO_GL=egl python main.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path
import time
import cv2
import threading

try:
    from lxml import etree
    _HAS_LXML = True
except ImportError:
    import xml.etree.ElementTree as etree
    _HAS_LXML = False

# ============ ПУТИ ============
SCRIPT_DIR = Path(__file__).parent.resolve()
REPOS_DIR  = SCRIPT_DIR / "mujoco_menagerie"
ROBOT_XML  = REPOS_DIR / "low_cost_robot_arm" / "low_cost_robot_arm.xml"
ROBOT_DIR  = ROBOT_XML.parent
PATCHED_ROBOT_XML = ROBOT_DIR / "low_cost_robot_arm_with_rail.xml"
SCENE_XML  = SCRIPT_DIR / "scene_generated.xml"
DEBUG_DIR  = SCRIPT_DIR / "debug_frames"
DEBUG_DIR.mkdir(exist_ok=True)

# ============ ГЕОМЕТРИЯ ШКАФА ============
DRAWER_FRONT_X = -0.24
DRAWER_Z       = 0.165
DRAWER_DEPTH   = 0.12
DRAWER_W       = 0.15
DRAWER_H       = 0.09
DRAWER_RANGE   = 0.05          # 90 мм
HANDLE_OFFSET  = 0.020
HANDLE_SIZE    = (0.003, 0.008, 0.010)

DRAWER_YS    = [-0.16, 0.0, 0.16]
DRAWER_GAP_Y = 0.01

MISSION = [0, 1, 2, 2, 1, 0]

MARKER_Y_OFFSET = -0.035
MARKER_Z_OFFSET = 0.0
MARKER_X_OFFSET = 0.011

GRAB_CLEARANCE = 0.055
GRAB_Z_OFFSET  = 0.0
GRAB_Y_OFFSET  = +0.020

# --- проверка захвата / повтор ---
GRASP_CLOSED_FRAC_THRESHOLD = 0.97
MAX_GRASP_ATTEMPTS = 6

GRASP_OFFSET_SEQUENCE = [
    ( 0.000,  0.000),
    (+0.030,  0.000),
    ( 0.000, +0.010),
    ( 0.000, -0.010),
    (-0.040,  0.000),
    (+0.080,  0.000),
]

# --- прижим клешни после захвата ---
GRASP_SQUEEZE = 0.06

# --- плавное отпускание ---
T_HOLD_OPEN_DUR        = 2.0
T_RELEASE_OPEN_DUR     = 1.2

CAB_BACK_X   = DRAWER_FRONT_X - 0.16
CAB_CENTER_X = (CAB_BACK_X + DRAWER_FRONT_X) / 2
CAB_CENTER_Z = DRAWER_Z
CAB_HALF_X   = (DRAWER_FRONT_X - CAB_BACK_X) / 2
CAB_HALF_Z   = 0.06
WALL         = 0.005

_total_y     = max(DRAWER_YS) - min(DRAWER_YS) + DRAWER_W + 2 * DRAWER_GAP_Y
CAB_HALF_Y   = _total_y / 2.0
CAB_CENTER_Y = (max(DRAWER_YS) + min(DRAWER_YS)) / 2.0

# ============ СДВИГ БАЗЫ РУКИ ============
# База ДАЛЬШЕ от шкафа (положительный X) — рука вытягивается сильнее,
# pitch не упирается в максимум при DRAWER_RANGE=0.09
BASE_SHIFT_X = 0.0

# ============ РЕЛЬСА (УСИЛЕНА) ============
RAIL_Y_RANGE       = 0.30
RAIL_STOP_TOL      = 0.005
RAIL_STOP_TIMEOUT  = 6.0
RAIL_KP = 20000.0
RAIL_KV = 800.0
RAIL_FORCE_RANGE   = 500.0
RAIL_DAMPING       = 30.0
RAIL_FRICTIONLOSS  = 20.0

RAIL_MAX_VEL       = 0.10
RAIL_MAX_ACC       = 0.25
RAIL_MIN_DUR       = 1.2

# ============ ДИНАМИКА ЯЩИКА (КАК В РАБОЧЕМ КОДЕ) ============
STIFFNESS   = 5.0
DAMPING     = 1.5
MASS_FRONT  = 0.05
MASS_BOX    = 0.15
MASS_HANDLE = 0.01

# ============ УПРАВЛЕНИЕ ============
GRIPPER_OPEN_FRAC  = 0.0
GRIPPER_CLOSE_FRAC = 0.9

T_REACH_OPEN  = 0.25
T_REACH_ALIGN = 0.60
T_REACH_DUR   = 3.5
T_GRASP_DUR   = 2.5
T_PULL_DUR    = 2.5
T_RETURN_DUR  = 2.5
T_DRAWER_TOTAL = (T_REACH_DUR + T_GRASP_DUR + T_PULL_DUR
                  + T_HOLD_OPEN_DUR + T_RELEASE_OPEN_DUR
                  + T_RETURN_DUR)

HOME_QPOS_OVERRIDE = np.array([0.0, 0.5, 0.2, 0.0, 0.0])

# ============ ARUCO ============
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
ARUCO_SIZE_M  = 0.04
ARUCO_IDS     = [i for i in range(len(DRAWER_YS))]

ARUCO_WORLD_R = np.array([
    [ 0, 0, 1],
    [-1, 0, 0],
    [ 0, 1, 0],
], dtype=float)

ARUCO_WORLD_POS_BY_ID = {
    mid: np.array([DRAWER_FRONT_X + MARKER_X_OFFSET,
                   DRAWER_YS[i] + MARKER_Y_OFFSET,
                   DRAWER_Z + MARKER_Z_OFFSET])
    for i, mid in enumerate(ARUCO_IDS)
}

# ============ КАМЕРА ============
CAM_NAME        = "hand_cam"
CAM_POS_WORLD   = np.array([0.05, 0.0, 0.45])
CAM_TARGET      = np.array([DRAWER_FRONT_X, 0.0, DRAWER_Z])
CAM_FOVY_DEG    = 50.0

N_AVG_FRAMES    = 10
MAX_SCAN_TRIES  = 20
SCAN_TIMEOUT    = 4.0


def s_curve(t, T):
    if T <= 0:
        return 1.0
    tau = np.clip(t / T, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def look_at_xyaxes(cam_pos, target):
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, world_up)) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.concatenate([right, up])


def update_camera_pose_world(model, data, rail_body_name="rail_base"):
    cam_id = model.camera(CAM_NAME).id
    rail_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rail_body_name)
    if rail_bid < 0:
        return
    p_rail = data.xpos[rail_bid]
    model.cam_pos[cam_id] = p_rail + CAM_POS_WORLD


def compute_cam_Rt_world(model, data, rail_body_name="rail_base"):
    rail_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rail_body_name)
    p_rail = data.xpos[rail_bid]
    t_w_cam = p_rail + CAM_POS_WORLD
    xy = look_at_xyaxes(t_w_cam, CAM_TARGET)
    right = xy[0:3]
    up    = xy[3:6]
    forward = -np.cross(right, up)
    forward /= np.linalg.norm(forward) + 1e-12
    back = -forward
    R_w_cam = np.column_stack([right, up, back])
    return R_w_cam, t_w_cam


# ============================================================
#  ПАТЧ XML РУКИ
# ============================================================
def build_patched_robot_xml(src_xml: Path, dst_xml: Path, rail_range: float):
    if not src_xml.exists():
        raise FileNotFoundError(f"нет XML руки: {src_xml}")

    tree = etree.parse(str(src_xml))
    root = tree.getroot()

    assets_dir = (src_xml.parent / "assets").resolve()
    if not assets_dir.exists():
        assets_dir = src_xml.parent.resolve()
    compiler = root.find("compiler")
    if compiler is None:
        compiler = etree.Element("compiler")
        root.insert(0, compiler)
    compiler.set("meshdir", assets_dir.as_posix())
    compiler.set("texturedir", assets_dir.as_posix())
    print(f"[INFO] meshdir -> {assets_dir.as_posix()}")

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("в XML руки нет <worldbody>")

    base_body = None
    for b in worldbody.findall("body"):
        if b.get("name") == "base_link":
            base_body = b
            break
    if base_body is None:
        base_body = worldbody.find("body")
    if base_body is None:
        raise RuntimeError("в <worldbody> нет ни одного <body>")

    existing_rail = None
    for b in worldbody.findall("body"):
        if b.get("name") == "rail_base":
            existing_rail = b
            break

    if existing_rail is None:
        rail_base = etree.Element("body")
        rail_base.set("name", "rail_base")
        rail_base.set("pos", f"{BASE_SHIFT_X} 0 0")

        rail_joint = etree.SubElement(rail_base, "joint")
        rail_joint.set("name", "rail_joint")
        rail_joint.set("type", "slide")
        rail_joint.set("axis", "0 1 0")
        rail_joint.set("range", f"{-rail_range} {rail_range}")
        rail_joint.set("limited", "true")
        rail_joint.set("damping", f"{RAIL_DAMPING}")
        rail_joint.set("frictionloss", f"{RAIL_FRICTIONLOSS}")

        worldbody.remove(base_body)
        rail_base.append(base_body)
        worldbody.append(rail_base)
        print(f"[INFO] рельса: base_link -> rail_base "
              f"(pos_x={BASE_SHIFT_X:+.3f}, range ±{rail_range} по Y), "
              f"damping={RAIL_DAMPING}, frictionloss={RAIL_FRICTIONLOSS}")

    actuator = root.find("actuator")
    if actuator is None:
        actuator = etree.SubElement(root, "actuator")

    has_rail_act = any((a.get("name") == "rail_act") for a in actuator)
    if not has_rail_act:
        rail_act = etree.SubElement(actuator, "position")
        rail_act.set("name", "rail_act")
        rail_act.set("joint", "rail_joint")
        rail_act.set("kp", f"{RAIL_KP}")
        rail_act.set("kv", f"{RAIL_KV}")
        rail_act.set("ctrlrange", f"{-rail_range} {rail_range}")
        rail_act.set("forcerange", f"{-RAIL_FORCE_RANGE} {RAIL_FORCE_RANGE}")
        print(f"[INFO] актуатор rail_act добавлен (kp={RAIL_KP}, kv={RAIL_KV}, "
              f"forcerange=±{RAIL_FORCE_RANGE})")

    for b in root.iter("body"):
        for c in list(b.findall("camera")):
            if c.get("name") == CAM_NAME:
                b.remove(c)

    if _HAS_LXML:
        dst_xml.write_bytes(etree.tostring(tree, pretty_print=True,
                                           xml_declaration=True, encoding="utf-8"))
    else:
        etree.indent(tree, space="  ")
        tree.write(str(dst_xml), encoding="utf-8", xml_declaration=True)

    print(f"[INFO] патченный XML руки -> {dst_xml}")


# ============================================================
#  ARUCO PNG
# ============================================================
def ensure_aruco_png(marker_id: int, out_path: Path):
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    img = cv2.aruco.generateImageMarker(d, marker_id, 400)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60,
                             cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(out_path), img)
    print(f"[INFO] ArUco id={marker_id} PNG -> {out_path}")


# ============================================================
#  СЦЕНА
# ============================================================
def build_scene_xml():
    cx, cy, cz = CAB_CENTER_X, CAB_CENTER_Y, CAB_CENTER_Z
    hx, hy, hz = CAB_HALF_X, CAB_HALF_Y, CAB_HALF_Z
    w = WALL
    aruco_half = ARUCO_SIZE_M / 2.0

    aruco_pngs = []
    for mid in ARUCO_IDS:
        p = SCRIPT_DIR / f"aruco_marker_{mid}.png"
        ensure_aruco_png(mid, p)
        aruco_pngs.append((mid, p))

    asset_lines = []
    for mid, p in aruco_pngs:
        asset_lines.append(
            f'    <texture name="aruco_tex_{mid}" type="2d" file="{p.as_posix()}"/>')
        asset_lines.append(
            f'    <material name="aruco_mat_{mid}" texture="aruco_tex_{mid}" rgba="1 1 1 1"/>')
    asset_block = "\n".join(asset_lines)

    drawers_xml = []
    for i, y in enumerate(DRAWER_YS):
        mid = ARUCO_IDS[i]
        drawers_xml.append(f"""
    <body name="drawer_body_{i}" pos="{DRAWER_FRONT_X} {y} {DRAWER_Z}">
      <joint name="drawer_slide_{i}" type="slide" axis="1 0 0"
             range="0 {DRAWER_RANGE}" stiffness="{STIFFNESS}"
             damping="{DAMPING}" springref="0" limited="true"/>
      <geom name="drawer_front_{i}" type="box" pos="0 0 0"
            size="0.01 {DRAWER_W/2} {DRAWER_H/2}"
            mass="{MASS_FRONT}" rgba="0.75 0.75 0.80 1"
            friction="1.5 0.01 0.001" contype="4" conaffinity="5"/>
      <geom name="drawer_box_{i}" type="box" pos="{-DRAWER_DEPTH/2 + 0.01} 0 0"
            size="{DRAWER_DEPTH/2} {DRAWER_W/2 - 0.01} {DRAWER_H/2 - 0.005}"
            mass="{MASS_BOX}" rgba="0.80 0.80 0.85 1"
            friction="0.5 0.005 0.0001" contype="4" conaffinity="5"/>
      <geom name="drawer_handle_{i}" type="box" pos="{HANDLE_OFFSET} 0 0"
            size="{HANDLE_SIZE[0]} {HANDLE_SIZE[1]} {HANDLE_SIZE[2]}"
            mass="{MASS_HANDLE}" rgba="0.10 0.10 0.10 1"
            friction="10.0 0.05 0.005" contype="1" conaffinity="1"/>
      <geom name="aruco_geom_{i}" type="box"
            pos="{MARKER_X_OFFSET} {MARKER_Y_OFFSET} {MARKER_Z_OFFSET}"
            size="0.001 {aruco_half} {aruco_half}"
            material="aruco_mat_{mid}"
            contype="0" conaffinity="0"/>
    </body>""")
    drawers_block = "\n".join(drawers_xml)

    xy = look_at_xyaxes(CAM_POS_WORLD, CAM_TARGET)
    xy_str = " ".join(f"{v:.6f}" for v in xy)

    xml = f"""<mujoco model="drawer_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"
          cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <include file="{PATCHED_ROBOT_XML.as_posix()}"/>
  <asset>
{asset_block}
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <light pos="0.5 0.5 1.0" dir="-0.5 -0.5 -0.7" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.85 0.85 0.85 1"
          contype="16" conaffinity="16"/>

    <camera name="{CAM_NAME}" pos="{CAM_POS_WORLD[0]} {CAM_POS_WORLD[1]} {CAM_POS_WORLD[2]}"
            xyaxes="{xy_str}" fovy="{CAM_FOVY_DEG}"/>

    <body name="cabinet" pos="0 0 0">
      <geom name="cab_back" type="box"
            pos="{cx - hx + w} {cy} {cz}"
            size="{w} {hy} {hz}"
            rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_top" type="box"
            pos="{cx} {cy} {cz + hz - w}"
            size="{hx} {hy} {w}"
            rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_bottom" type="box"
            pos="{cx} {cy} {cz - hz + w}"
            size="{hx} {hy} {w}"
            rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_left" type="box"
            pos="{cx} {cy + hy - w} {cz}"
            size="{hx} {w} {hz}"
            rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_right" type="box"
            pos="{cx} {cy - hy + w} {cz}"
            size="{hx} {w} {hz}"
            rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
    </body>
{drawers_block}
  </worldbody>
</mujoco>"""
    SCENE_XML.write_text(xml, encoding="utf-8")
    print(f"[INFO] scene XML -> {SCENE_XML}")


# ============================================================
#  УТИЛИТЫ
# ============================================================
def build_camera_matrix(width, height, fovy_deg):
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]], dtype=float)


def debug_frame_stats(rgb, name):
    mean = rgb.mean(); std = rgb.std(); nonzero = (rgb > 10).mean()
    print(f"[DEBUG] кадр {name}: mean={mean:.1f} std={std:.1f} "
          f"min={rgb.min()} max={rgb.max()} доля_ярких={nonzero*100:.1f}%")


def save_debug_frame(rgb, name):
    bgr = rgb[:, :, ::-1].copy()
    path = DEBUG_DIR / name
    cv2.imwrite(str(path), bgr)
    debug_frame_stats(rgb, name)
    return path


# ============================================================
#  RENDER-ПОТОК
# ============================================================
class OffscreenRendererThread(threading.Thread):
    def __init__(self, model, data, lock, cam_name=CAM_NAME):
        super().__init__(daemon=True)
        self.model = model
        self.data = data
        self.lock = lock
        self.cam_name = cam_name
        self.requests = []
        self.stop_event = threading.Event()
        self.renderer = None
        self.ready = threading.Event()
        self.error = None

    def request_frame(self, name):
        ev = threading.Event()
        result = {}
        self.requests.append((name, ev, result))
        ev.wait(timeout=10.0)
        return result if ev.is_set() else None

    def run(self):
        try:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.ready.set()
        except Exception as e:
            self.error = e
            self.ready.set()
            return

        while not self.stop_event.is_set():
            if not self.requests:
                time.sleep(0.01)
                continue
            name, ev, result = self.requests.pop(0)
            try:
                with self.lock:
                    self.renderer.update_scene(self.data, camera=self.cam_name)
                    rgb = self.renderer.render()
                    R_w_cam, t_w_cam = compute_cam_Rt_world(self.model, self.data)
                    result["R_w_cam_geom"] = R_w_cam
                    result["t_w_cam_geom"] = t_w_cam
                save_debug_frame(rgb, name)
                ev.set()
            except Exception as e:
                print(f"[WARN] ошибка рендера {name}: {e}")
                ev.set()

        if self.renderer is not None:
            self.renderer.close()

    def stop(self):
        self.stop_event.set()
        self.join(timeout=2.0)


# ============================================================
#  ARUCO ДЕТЕКТ
# ============================================================
def detect_aruco_poses(bgr, model, handle_local_by_id):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE

    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(bgr)
    if ids is None:
        return {}

    fovy_deg = model.cam_fovy[model.camera(CAM_NAME).id]
    K = build_camera_matrix(bgr.shape[1], bgr.shape[0], fovy_deg)
    dist = np.zeros(5)
    s = ARUCO_SIZE_M / 2.0
    tag_3d = np.array([
        [-s,  s, 0],
        [ s,  s, 0],
        [ s, -s, 0],
        [-s, -s, 0],
    ], dtype=np.float64)

    results = {}
    for det_idx, mid in enumerate(ids.flatten()):
        mid = int(mid)
        if mid not in handle_local_by_id:
            continue
        img_corners = corners[det_idx][0].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(tag_3d, img_corners, K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        R_cam_tag, _ = cv2.Rodrigues(rvec)
        t_cam_tag = tvec.reshape(3)

        R_tag_cam = R_cam_tag.T
        t_tag_cam = -R_tag_cam @ t_cam_tag
        R_w_tag = ARUCO_WORLD_R
        t_w_tag = ARUCO_WORLD_POS_BY_ID[mid]
        R_w_cam = R_w_tag @ R_tag_cam
        t_w_cam = t_w_tag + R_w_tag @ t_tag_cam

        handle_local = handle_local_by_id[mid]
        handle_cam = t_cam_tag + R_cam_tag @ handle_local
        handle_world = t_w_cam + R_w_cam @ handle_cam

        true_marker = ARUCO_WORLD_POS_BY_ID[mid]
        err_marker = np.linalg.norm(t_w_tag - true_marker)
        print(f"[POSE] id={mid}: t_w_tag={np.round(t_w_tag, 4)}, "
              f"true_marker={np.round(true_marker, 4)}, "
              f"err_marker={err_marker*1000:.1f} mm, "
              f"normal={np.round(R_w_tag[:, 2], 3)}")

        results[mid] = {
            "handle_world": handle_world,
            "t_w_tag": t_w_tag,
            "R_w_tag": R_w_tag,
        }
    return results


# ============================================================
#  MAIN
# ============================================================
def main():
    if not ROBOT_XML.exists():
        print(f"[FATAL] Не найден XML модели: {ROBOT_XML}")
        return

    build_patched_robot_xml(src_xml=ROBOT_XML, dst_xml=PATCHED_ROBOT_XML,
                            rail_range=RAIL_Y_RANGE)
    build_scene_xml()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data  = mujoco.MjData(model)

    gripper_act, rail_act, arm_acts = None, None, []
    for i in range(model.nu):
        n = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
        if "gripper" in n or "finger" in n:
            gripper_act = i
        elif "rail" in n:
            rail_act = i
        else:
            arm_acts.append(i)

    gripper_joint, rail_joint = None, None
    drawer_joints = []
    arm_joint_ids = []
    for i in range(model.njnt):
        n = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").lower()
        if "rail" in n:
            rail_joint = i
            continue
        if "drawer_slide" in n:
            drawer_joints.append(i)
            continue
        if "moving" in n or "finger" in n or "gripper" in n:
            gripper_joint = i
        else:
            arm_joint_ids.append(i)

    assert rail_joint is not None, "нет rail_joint"
    assert gripper_joint is not None, "нет gripper_joint"
    assert len(drawer_joints) == len(DRAWER_YS), \
        f"ожидалось {len(DRAWER_YS)} drawer_slide, найдено {len(drawer_joints)}"

    n_arm = len(arm_acts)
    assert n_arm == len(arm_joint_ids), \
        f"arm_acts={n_arm}, arm_joints={len(arm_joint_ids)}"

    ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                   "gripper_static_finger")
    if ee_body_id < 0:
        ee_body_id = model.jnt_bodyid[gripper_joint]

    drawer_qpos_adrs = [model.jnt_qposadr[j] for j in drawer_joints]
    arm_qpos_adrs    = [model.jnt_qposadr[j] for j in arm_joint_ids]
    rail_qpos_adr    = model.jnt_qposadr[rail_joint]
    grip_qpos_adr    = model.jnt_qposadr[gripper_joint]

    print(f"[INFO] arm_acts={arm_acts}  gripper_act={gripper_act}  rail_act={rail_act}")
    print(f"[INFO] ee_body={mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_id)}")
    print(f"[INFO] MISSION (индексы ящиков) = {MISSION}")
    print(f"[INFO] BASE_SHIFT_X = {BASE_SHIFT_X:+.3f} m")
    print(f"[INFO] DRAWER_RANGE = {DRAWER_RANGE:.3f} m")
    print(f"[INFO] STIFFNESS = {STIFFNESS:.3f}, GRASP_SQUEEZE = {GRASP_SQUEEZE:.3f}")

    g_low, g_high = model.actuator_ctrlrange[gripper_act]
    g_open  = g_low + (g_high - g_low) * GRIPPER_OPEN_FRAC
    g_close = g_low + (g_high - g_low) * GRIPPER_CLOSE_FRAC
    print(f"[INFO] gripper: open={g_open:.3f}, close={g_close:.3f}")

    mujoco.mj_forward(model, data)
    for k, adr in enumerate(arm_qpos_adrs):
        if k < len(HOME_QPOS_OVERRIDE):
            data.qpos[adr] = HOME_QPOS_OVERRIDE[k]
    data.qpos[grip_qpos_adr] = g_close
    data.qpos[rail_qpos_adr] = 0.0
    mujoco.mj_forward(model, data)

    update_camera_pose_world(model, data)
    mujoco.mj_forward(model, data)

    home_arm_qpos = np.array([data.qpos[adr] for adr in arm_qpos_adrs])
    home_ee = data.xpos[ee_body_id].copy()
    R_w_cam0, t_w_cam0 = compute_cam_Rt_world(model, data)
    print(f"[INFO] home EE = {np.round(home_ee, 4)}")
    print(f"[INFO] камера(geom): pos={np.round(t_w_cam0, 4)}, "
          f"forward={np.round(-R_w_cam0[:, 2], 3)}, "
          f"right={np.round(R_w_cam0[:, 0], 3)}, "
          f"up={np.round(R_w_cam0[:, 1], 3)}")

    handle_local_by_id = {}
    handle_true_by_id  = {}
    for i, mid in enumerate(ARUCO_IDS):
        aruco_gid  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"aruco_geom_{i}")
        handle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"drawer_handle_{i}")
        marker_true = data.geom_xpos[aruco_gid].copy()
        handle_true = data.geom_xpos[handle_gid].copy()
        handle_local = ARUCO_WORLD_R.T @ (handle_true - marker_true)
        handle_local_by_id[mid] = handle_local
        handle_true_by_id[mid]  = handle_true
        print(f"[INFO] ящик {i} (ArUco id={mid}): handle_local={np.round(handle_local,4)}")

    render_lock = threading.Lock()
    render_thread = OffscreenRendererThread(model, data, render_lock)
    render_thread.start()
    render_thread.ready.wait(timeout=5.0)
    if render_thread.error is not None:
        print(f"[FATAL] Renderer не создан: {render_thread.error}")
        return

    scratch = mujoco.MjData(model)

    def print_joint_margins(tag, q_vec):
        print(f"[{tag}] углы и запас до пределов:")
        for k, jid in enumerate(arm_joint_ids):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{k}"
            lo, hi = model.jnt_range[jid]
            q = q_vec[k]
            m_lo = q - lo
            m_hi = hi - q
            flag = ""
            if m_lo < 0.05:
                flag = " ← УПЁРЛОСЬ В МИНИМУМ"
            elif m_hi < 0.05:
                flag = " ← УПЁРЛОСЬ В МАКСИМУМ"
            print(f"  {jname:20s} q={q:+.4f}  range=[{lo:+.3f},{hi:+.3f}]  "
                  f"lo_margin={m_lo:+.3f}  hi_margin={m_hi:+.3f}{flag}")

    def print_drawer_open(tag, drawer_idx):
        dq = float(data.qpos[drawer_qpos_adrs[drawer_idx]])
        frac = dq / DRAWER_RANGE if DRAWER_RANGE > 0 else 0.0
        print(f"[{tag}] ящик {drawer_idx}: open={dq*1000:+.1f} mm "
              f"({frac*100:.1f}% от {DRAWER_RANGE*1000:.0f} mm)")        

    def ik_wrap(target, q_init, gripper_qpos, rail_target, n_restarts=4, n_iter=1000):
        """IK без штрафа по Y — стабильный, как в рабочем коде."""
        best_q, best_err = None, float('inf')
        rng = np.random.default_rng(42)
        starts = [q_init] + [np.clip(q_init + rng.normal(0, 0.3, size=n_arm),
                                    model.jnt_range[arm_joint_ids, 0],
                                    model.jnt_range[arm_joint_ids, 1])
                            for _ in range(n_restarts - 1)]
        dof_cols = [model.jnt_dofadr[j] for j in arm_joint_ids]
        for q0 in starts:
            jacp = np.zeros((3, model.nv))
            q = q0.copy()
            for _ in range(n_iter):
                scratch.qpos[:] = 0
                for k, adr in enumerate(arm_qpos_adrs):
                    scratch.qpos[adr] = q[k]
                scratch.qpos[grip_qpos_adr] = gripper_qpos
                scratch.qpos[rail_qpos_adr] = rail_target
                mujoco.mj_kinematics(model, scratch)
                mujoco.mj_comPos(model, scratch)
                err = target - scratch.xpos[ee_body_id]
                if np.linalg.norm(err) < 5e-4:
                    break
                mujoco.mj_jacBody(model, scratch, jacp, None, ee_body_id)
                J = jacp[:, dof_cols]
                dq = J.T @ np.linalg.solve(J @ J.T + 0.01 * np.eye(3), err)
                q = np.clip(q + 0.8 * dq,
                            model.jnt_range[arm_joint_ids, 0],
                            model.jnt_range[arm_joint_ids, 1])
            scratch.qpos[:] = 0
            for k, adr in enumerate(arm_qpos_adrs):
                scratch.qpos[adr] = q[k]
            scratch.qpos[grip_qpos_adr] = gripper_qpos
            scratch.qpos[rail_qpos_adr] = rail_target
            mujoco.mj_kinematics(model, scratch)
            err_final = np.linalg.norm(target - scratch.xpos[ee_body_id])
            if err_final < best_err:
                best_err, best_q = err_final, q
            if best_err < 1e-3:
                break
        return best_q, best_err

    def set_arm(q):
        for j, act_id in enumerate(arm_acts):
            data.ctrl[act_id] = q[j]

    mission_idx = 0
    state = "MOVE_RAIL"
    state_t0 = time.time()

    target_drawer_idx = None
    target_aruco_id = None
    rail_target = 0.0
    rail_cmd = 0.0
    rail_move_t0 = 0.0
    rail_move_start = 0.0
    rail_move_dur = 1.0
    handle_closed = None
    align_q = grab_q = pull_q = None
    grab_target = align_target = None
    reach_t0 = None
    grasp_hold_q = None
    grasp_hold_grip = None
    grasp_hold_grip_locked = None
    grasp_attempts = 0
    scan_results = []
    scan_attempts = 0
    scan_t0 = 0.0

    pull_ee_start = None
    hold_grip_at_start = None

    t_global = time.time()
    last_log = -1.0
    mission_done = False
    skipped = []

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t = time.time() - t_global
            if mission_done:
                with render_lock:
                    set_arm(home_arm_qpos)
                    data.ctrl[gripper_act] = g_close
                    data.ctrl[rail_act] = rail_cmd
                    update_camera_pose_world(model, data)
                    mujoco.mj_step(model, data)
                viewer.sync()
                if t - last_log >= 1.0:
                    print(f"t={t:5.1f}s DONE (skipped={skipped})")
                    last_log = t
                time.sleep(0.002)
                if t > 999:
                    break
                continue

            if state == "MOVE_RAIL":
                target_drawer_idx = MISSION[mission_idx]
                target_aruco_id   = ARUCO_IDS[target_drawer_idx]
                rail_target = float(np.clip(
                    DRAWER_YS[target_drawer_idx] - home_ee[1],
                    -RAIL_Y_RANGE, RAIL_Y_RANGE))

                # СБРОС rail_cmd на текущее положение рельсы — чтобы рельса
                # не ехала сначала к старому rail_target!
                rail_cmd = float(data.qpos[rail_qpos_adr])

                dist = abs(rail_target - data.qpos[rail_qpos_adr])
                T_vel = 2.0 * dist / max(RAIL_MAX_VEL, 1e-3)
                T_acc = 2.0 * RAIL_MAX_VEL / max(RAIL_MAX_ACC, 1e-3)
                rail_move_dur = max(RAIL_MIN_DUR, T_vel, T_acc)

                rail_move_t0 = time.time()
                rail_move_start = float(data.qpos[rail_qpos_adr])
                print(f"\n[MISSION {mission_idx+1}/{len(MISSION)}] "
                      f"ящик {target_drawer_idx} (ArUco id={target_aruco_id}), "
                      f"rail: {rail_move_start:+.3f} -> {rail_target:+.3f}, "
                      f"T={rail_move_dur:.2f}s")
                state = "WAIT_STOP"
                state_t0 = time.time()

            elif state == "WAIT_STOP":
                a = (time.time() - rail_move_t0) / rail_move_dur
                if a >= 1.0:
                    rail_cmd = rail_target
                else:
                    s = s_curve(a * rail_move_dur, rail_move_dur)
                    rail_cmd = rail_move_start + s * (rail_target - rail_move_start)

                q_now = data.qpos[rail_qpos_adr]
                err = abs(q_now - rail_target)
                done_cmd = a >= 1.0
                if done_cmd and err < RAIL_STOP_TOL:
                    print(f"[STOP] рельса остановлена: q={q_now:+.4f}, "
                          f"err={err*1000:.1f} mm -> SCAN")
                    rail_cmd = rail_target
                    state = "SCAN"
                    state_t0 = time.time()
                    scan_results = []
                    scan_attempts = 0
                    scan_t0 = time.time()
                elif time.time() - state_t0 > RAIL_STOP_TIMEOUT:
                    print(f"[WARN] рельса не остановилась за {RAIL_STOP_TIMEOUT}s, "
                          f"err={err*1000:.1f} mm -> SCAN (force)")
                    rail_cmd = rail_target
                    state = "SCAN"
                    state_t0 = time.time()
                    scan_results = []
                    scan_attempts = 0
                    scan_t0 = time.time()

            elif state == "SCAN":
                if (len(scan_results) < N_AVG_FRAMES and
                        scan_attempts < MAX_SCAN_TRIES and
                        (time.time() - scan_t0) < SCAN_TIMEOUT):
                    scan_attempts += 1
                    name = f"cam_m{mission_idx}_scan_{scan_attempts}.png"
                    snap = render_thread.request_frame(name)
                    if snap:
                        bgr = cv2.imread(str(DEBUG_DIR / name))
                        if bgr is not None:
                            res = detect_aruco_poses(bgr, model, handle_local_by_id)
                            found_ids = list(res.keys()) if res else []
                            if target_aruco_id in res:
                                scan_results.append(res[target_aruco_id]["handle_world"])
                                print(f"[SCAN] попытка {scan_attempts}: "
                                      f"ArUco {target_aruco_id} найден, "
                                      f"{len(scan_results)}/{N_AVG_FRAMES}, "
                                      f"ids={found_ids}")
                            else:
                                print(f"[SCAN] попытка {scan_attempts}: "
                                      f"целевой {target_aruco_id} НЕ найден, "
                                      f"ids={found_ids}")
                    time.sleep(0.05)
                else:
                    if scan_results:
                        handle_closed = np.mean(scan_results, axis=0)
                        std_est = np.std(scan_results, axis=0)
                        err_true = np.linalg.norm(
                            handle_closed - handle_true_by_id[target_aruco_id])
                        print(f"[SCAN] handle_closed={np.round(handle_closed,4)}, "
                              f"std={np.round(std_est*1000,1)} mm, "
                              f"err_true={err_true*1000:.1f} mm")
                        if err_true > 0.015:
                            print(f"[WARN] оценка плохая ({err_true*1000:.1f} mm), "
                                  f"fallback на истинную ручку")
                            handle_closed = handle_true_by_id[target_aruco_id].copy()
                    else:
                        print(f"[WARN] ArUco id={target_aruco_id} не найден, "
                              f"fallback на истинную ручку")
                        handle_closed = handle_true_by_id[target_aruco_id].copy()

                    grasp_hold_grip_locked = None

                    attempt_idx = min(grasp_attempts, len(GRASP_OFFSET_SEQUENCE) - 1)
                    dy, dz = GRASP_OFFSET_SEQUENCE[attempt_idx]
                    print(f"[SCAN] попытка захвата {grasp_attempts+1}/{MAX_GRASP_ATTEMPTS}, "
                          f"смещение dy={dy*1000:+.1f} mm, dz={dz*1000:+.1f} mm")

                    grab_target = np.array([handle_closed[0] + GRAB_CLEARANCE,
                                            handle_closed[1] + GRAB_Y_OFFSET + dy,
                                            handle_closed[2] + GRAB_Z_OFFSET + dz])
                    align_target = np.array([home_ee[0],
                                             handle_closed[1],
                                             handle_closed[2]])
                    align_q, e_a = ik_wrap(align_target, home_arm_qpos, g_close,
                                           rail_target, n_restarts=10, n_iter=1000)
                    grab_q,  e_g = ik_wrap(grab_target,  align_q,       g_close,
                                           rail_target, n_restarts=20, n_iter=1500)
                    pull_ee = np.array([grab_target[0] + DRAWER_RANGE,
                                        grab_target[1],
                                        grab_target[2]])
                    pull_q,  e_p = ik_wrap(pull_ee, grab_q, g_close,
                                           rail_target, n_restarts=20, n_iter=1500)
                    print(f"[IK] align={e_a*1000:.1f} mm, grab={e_g*1000:.1f} mm, "
                          f"pull={e_p*1000:.1f} mm")

                    print_joint_margins("IK-JOINTS pull_q", pull_q)
                    print_joint_margins("IK-JOINTS grab_q", grab_q)

                    scratch.qpos[:] = 0
                    for k, adr in enumerate(arm_qpos_adrs):
                        scratch.qpos[adr] = pull_q[k]
                    scratch.qpos[grip_qpos_adr] = g_close
                    scratch.qpos[rail_qpos_adr] = rail_target
                    mujoco.mj_kinematics(model, scratch)
                    ee_pull_check = scratch.xpos[ee_body_id]
                    dy_check = (ee_pull_check[1] - grab_target[1]) * 1000
                    dx_check = (ee_pull_check[0] - pull_ee[0]) * 1000
                    print(f"[IK-CHECK] pull_q -> ee={np.round(ee_pull_check,4)}, "
                          f"target={np.round(pull_ee,4)}, "
                          f"dY={dy_check:+.1f} mm, dX={dx_check:+.1f} mm")

                    state = "OPEN_REACH"
                    state_t0 = time.time()
                    reach_t0 = time.time()

            elif state == "OPEN_REACH":
                a = (time.time() - reach_t0) / T_REACH_DUR
                if a >= 1.0:
                    state = "GRASP"
                    state_t0 = time.time()
                    grasp_hold_q = None
                    grasp_hold_grip = None
                else:
                    if a < T_REACH_OPEN:
                        b = a / T_REACH_OPEN
                        arm_target = home_arm_qpos
                        grip_val = g_close + (g_open - g_close) * b
                    elif a < T_REACH_ALIGN:
                        b = (a - T_REACH_OPEN) / (T_REACH_ALIGN - T_REACH_OPEN)
                        arm_target = home_arm_qpos + b * (align_q - home_arm_qpos)
                        grip_val = g_open
                    else:
                        b = (a - T_REACH_ALIGN) / (1.0 - T_REACH_ALIGN)
                        ee_t = align_target.copy()
                        ee_t[0] = align_target[0] + b * (grab_target[0] - align_target[0])
                        ee_t[2] = align_target[2] + b * (grab_target[2] - align_target[2])
                        arm_target, _ = ik_wrap(ee_t, align_q, g_open, rail_target, 2)
                        grip_val = g_open
                    with render_lock:
                        set_arm(arm_target)
                        data.ctrl[gripper_act] = grip_val
                        data.ctrl[rail_act] = rail_target
                        update_camera_pose_world(model, data)
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    if time.time() - last_log >= 0.5:
                        dq = data.qpos[drawer_qpos_adrs[target_drawer_idx]]
                        frac = dq / DRAWER_RANGE if DRAWER_RANGE > 0 else 0.0
                        ee_now = data.xpos[ee_body_id]
                        grip_now = data.qpos[grip_qpos_adr]
                        print(f"t={time.time()-t_global:5.1f}s "
                              f"M{mission_idx} PULL a={a:.2f} "
                              f"drawer={dq*1000:+.1f} mm ({frac*100:.1f}%) "
                              f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f}) "
                              f"grip={grip_now:.3f}")
                        last_log = time.time()
                    time.sleep(0.002)
                    continue

            elif state == "GRASP":
                if grasp_hold_q is None:
                    grasp_hold_q = np.array([data.qpos[adr] for adr in arm_qpos_adrs])
                    grasp_hold_grip = data.ctrl[gripper_act]
                    ee_g0 = data.xpos[ee_body_id]
                    print(f"[GRASP-START] ee={np.round(ee_g0,4)}, "
                          f"grip_now={data.qpos[grip_qpos_adr]:.3f}")
                a = (time.time() - state_t0) / T_GRASP_DUR
                if a >= 1.0:
                    grip_now = data.qpos[grip_qpos_adr]
                    denom = (g_close - g_open)
                    closed_frac = 0.0 if abs(denom) < 1e-6 else (grip_now - g_open) / denom
                    print(f"[GRASP] closed_frac={closed_frac:.3f} "
                          f"(порог={GRASP_CLOSED_FRAC_THRESHOLD}), "
                          f"grip_now={grip_now:.3f}, "
                          f"attempt={grasp_attempts+1}/{MAX_GRASP_ATTEMPTS}")

                    if closed_frac >= GRASP_CLOSED_FRAC_THRESHOLD:
                        grasp_attempts += 1
                        if grasp_attempts >= MAX_GRASP_ATTEMPTS:
                            print(f"[WARN] захват не удался {grasp_attempts} раз — "
                                  f"пропускаем ящик {target_drawer_idx}")
                            skipped.append(target_drawer_idx)
                            mission_idx += 1
                            grasp_attempts = 0
                            if mission_idx >= len(MISSION):
                                state = "DONE"
                                mission_done = True
                                print(f"\n[ALL DONE] миссия завершена "
                                      f"(открыто {len(MISSION)-len(skipped)}, "
                                      f"пропущено {len(skipped)})")
                            else:
                                state = "MOVE_RAIL"
                            state_t0 = time.time()
                            continue
                        else:
                            print(f"[RETRY] захват не удался — повторяем "
                                  f"(попытка {grasp_attempts+1}/{MAX_GRASP_ATTEMPTS}) "
                                  f"с новым смещением")
                            grasp_hold_q = None
                            grasp_hold_grip = None
                            grasp_hold_grip_locked = None
                            state = "SCAN"
                            state_t0 = time.time()
                            scan_results = []
                            scan_attempts = 0
                            scan_t0 = time.time()
                            continue
                    else:
                        grasp_attempts = 0
                        ee_g1 = data.xpos[ee_body_id]
                        grip_now = float(data.qpos[grip_qpos_adr])
                        if g_close > g_open:
                            grasp_hold_grip_locked = min(grip_now + GRASP_SQUEEZE, g_close)
                        else:
                            grasp_hold_grip_locked = max(grip_now - GRASP_SQUEEZE, g_close)
                        print(f"[GRASP-END] ee={np.round(ee_g1,4)}, "
                              f"grip_now={grip_now:.3f}, "
                              f"grip_locked={grasp_hold_grip_locked:.3f} "
                              f"(squeeze={GRASP_SQUEEZE:.3f})")
                        pull_ee_start = ee_g1.copy()
                        state = "PULL"
                        state_t0 = time.time()
                else:
                    arm_target = grasp_hold_q
                    grip_val = grasp_hold_grip + (g_close - grasp_hold_grip) * a
                    with render_lock:
                        set_arm(arm_target)
                        data.ctrl[gripper_act] = grip_val
                        data.ctrl[rail_act] = rail_target
                        update_camera_pose_world(model, data)
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(0.002)
                    continue

            elif state == "PULL":
                a = (time.time() - state_t0) / T_PULL_DUR
                if a >= 1.0:
                    state = "HOLD_OPEN"
                    state_t0 = time.time()
                    hold_grip_at_start = data.qpos[grip_qpos_adr]
                    ee_pull_end = data.xpos[ee_body_id]
                    print(f"[PULL-END] ee={np.round(ee_pull_end,4)}, "
                          f"dy_from_start={(ee_pull_end[1]-pull_ee_start[1])*1000:+.1f} mm, "
                          f"dx_from_start={(ee_pull_end[0]-pull_ee_start[0])*1000:+.1f} mm, "
                          f"grip_now={hold_grip_at_start:.3f}, "
                          f"grip_locked={grasp_hold_grip_locked:.3f}")
                    print_drawer_open("PULL-END", target_drawer_idx)
                    fact_q = np.array([data.qpos[adr] for adr in arm_qpos_adrs])
                    print_joint_margins("PULL-END-JOINTS fact", fact_q)
                else:
                    ee_t = grab_target.copy()
                    ee_t[0] = grab_target[0] + a * DRAWER_RANGE
                    arm_target, _ = ik_wrap(ee_t, grab_q, grasp_hold_grip_locked,
                                            rail_target, 2)
                    with render_lock:
                        set_arm(arm_target)
                        data.ctrl[gripper_act] = grasp_hold_grip_locked
                        data.ctrl[rail_act] = rail_target
                        update_camera_pose_world(model, data)
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    if time.time() - last_log >= 0.5:
                        dq = data.qpos[drawer_qpos_adrs[target_drawer_idx]]
                        ee_now = data.xpos[ee_body_id]
                        grip_now = data.qpos[grip_qpos_adr]
                        print(f"t={time.time()-t_global:5.1f}s "
                              f"M{mission_idx} PULL a={a:.2f} drawer={dq:+.3f} "
                              f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f}) "
                              f"dy={(ee_now[1]-pull_ee_start[1])*1000:+.1f} mm "
                              f"grip={grip_now:.3f}")
                        last_log = time.time()
                    time.sleep(0.002)
                    continue

            elif state == "HOLD_OPEN":
                a = (time.time() - state_t0) / T_HOLD_OPEN_DUR
                arm_target = pull_q
                with render_lock:
                    set_arm(arm_target)
                    data.ctrl[gripper_act] = grasp_hold_grip_locked
                    data.ctrl[rail_act] = rail_target
                    update_camera_pose_world(model, data)
                    mujoco.mj_step(model, data)
                viewer.sync()
                if a >= 1.0:
                    grip_now = data.qpos[grip_qpos_adr]
                    denom = (g_close - g_open)
                    closed_frac = 0.0 if abs(denom) < 1e-6 else (grip_now - g_open) / denom
                    grip_err = grasp_hold_grip_locked - grip_now
                    print(f"[HOLD_OPEN] ящик подержан {T_HOLD_OPEN_DUR:.1f} с; "
                          f"grip_now={grip_now:.3f}, ctrl={grasp_hold_grip_locked:.3f}, "
                          f"err={grip_err:+.4f}, closed_frac={closed_frac:.3f}")
                    print_drawer_open("HOLD_OPEN-END", target_drawer_idx)
                    state = "RELEASE_OPEN"
                    state_t0 = time.time()
                else:
                    if time.time() - last_log >= 0.5:
                        grip_now = data.qpos[grip_qpos_adr]
                        dq = data.qpos[drawer_qpos_adrs[target_drawer_idx]]
                        frac = dq / DRAWER_RANGE if DRAWER_RANGE > 0 else 0.0
                        print(f"t={time.time()-t_global:5.1f}s "
                              f"M{mission_idx} HOLD_OPEN a={a:.2f} "
                              f"grip={grip_now:.3f} "
                              f"drawer={dq*1000:+.1f} mm ({frac*100:.1f}%)")
                        last_log = time.time()
                    time.sleep(0.002)
                    continue

            elif state == "RELEASE_OPEN":
                a = (time.time() - state_t0) / T_RELEASE_OPEN_DUR
                if a >= 1.0:
                    grip_now = data.qpos[grip_qpos_adr]
                    print(f"[RELEASE_OPEN] клешня открыта: grip_now={grip_now:.3f} "
                          f"(g_open={g_open:.3f})")
                    print_drawer_open("RELEASE-END", target_drawer_idx)
                    state = "RETURN"
                    state_t0 = time.time()
                else:
                    s = s_curve(a * T_RELEASE_OPEN_DUR, T_RELEASE_OPEN_DUR)
                    grip_val = grasp_hold_grip_locked + s * (g_open - grasp_hold_grip_locked)
                    arm_target = pull_q
                    with render_lock:
                        set_arm(arm_target)
                        data.ctrl[gripper_act] = grip_val
                        data.ctrl[rail_act] = rail_target
                        update_camera_pose_world(model, data)
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    if time.time() - last_log >= 0.5:
                        print(f"t={time.time()-t_global:5.1f}s "
                              f"M{mission_idx} RELEASE_OPEN a={a:.2f} "
                              f"grip={data.qpos[grip_qpos_adr]:.3f}")
                        last_log = time.time()
                    time.sleep(0.002)
                    continue

            elif state == "RETURN":
                # РУКА НЕ ПОВОРАЧИВАЕТСЯ К ЦЕНТРУ!
                # Поза руки остаётся pull_q, меняется только рельса.
                # Ждём T_RETURN_DUR, держим pull_q, потом едем к следующему.
                a = (time.time() - state_t0) / T_RETURN_DUR
                arm_target = pull_q
                with render_lock:
                    set_arm(arm_target)
                    data.ctrl[gripper_act] = g_open
                    data.ctrl[rail_act] = rail_target
                    update_camera_pose_world(model, data)
                    mujoco.mj_step(model, data)
                viewer.sync()
                if a >= 1.0:
                    dq = data.qpos[drawer_qpos_adrs[target_drawer_idx]]
                    ee_now = data.xpos[ee_body_id]
                    print(f"[DONE] ящик {target_drawer_idx}: "
                          f"drawer={dq*1000:+.1f} mm "
                          f"({dq/DRAWER_RANGE*100:.1f}% от {DRAWER_RANGE*1000:.0f} mm), "
                          f"ee={np.round(ee_now,4)} "
                          f"(рука осталась в pull_q, не поворачивается)")
                    mission_idx += 1
                    grasp_attempts = 0
                    grasp_hold_grip_locked = None
                    if mission_idx >= len(MISSION):
                        state = "DONE"
                        mission_done = True
                        print(f"\n[ALL DONE] миссия завершена "
                              f"(открыто {len(MISSION)-len(skipped)}, "
                              f"пропущено {len(skipped)})")
                    else:
                        state = "MOVE_RAIL"
                    state_t0 = time.time()
                else:
                    if time.time() - last_log >= 0.5:
                        ee_now = data.xpos[ee_body_id]
                        dq = data.qpos[drawer_qpos_adrs[target_drawer_idx]]
                        frac = dq / DRAWER_RANGE if DRAWER_RANGE > 0 else 0.0
                        print(f"t={time.time()-t_global:5.1f}s "
                              f"M{mission_idx} RETURN a={a:.2f} "
                              f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f}) "
                              f"drawer={dq*1000:+.1f} mm ({frac*100:.1f}%) "
                              f"(рука в pull_q)")
                        last_log = time.time()
                    time.sleep(0.002)
                    continue

            with render_lock:
                set_arm(pull_q if pull_q is not None else home_arm_qpos)
                data.ctrl[gripper_act] = g_close
                data.ctrl[rail_act] = rail_cmd
                update_camera_pose_world(model, data)
                mujoco.mj_step(model, data)
            viewer.sync()

            if time.time() - last_log >= 0.5:
                print(f"t={time.time()-t_global:5.1f}s {state:10s} "
                      f"rail={data.qpos[rail_qpos_adr]:+.3f} "
                      f"rail_tgt={rail_target:+.3f} "
                      f"mission_idx={mission_idx}/{len(MISSION)}")
                last_log = time.time()

            time.sleep(0.002)

        render_thread.request_frame("cam_99_final.png")

    render_thread.stop()


if __name__ == "__main__":
    main()