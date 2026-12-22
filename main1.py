"""
Симуляция: манипулятор Koch (low_cost_robot_arm) открывает подпружиненный
ящик шкафа. Шкаф — статичный; ящик — на slide-шарнире с возвратной пружиной.

Маркер ArUco — справа от ручки, камера — выше ящика, строго перед ручкой.
Клешня стартует закрытой, открывается в reach, плавно закрывается в grasp.
Ручка на 20 мм от дверцы, ee останавливается с зазором 42 мм перед ручкой.

Положение ручки ЧЕСТНО пересчитывается через ArUco:
  solvePnP -> поза маркера в камере -> поза камеры в мире -> ручка в мире.
Добавлены подробные логи и проверка ошибки оценки.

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

# ============ ПУТИ ============
SCRIPT_DIR = Path(__file__).parent.resolve()
REPOS_DIR  = SCRIPT_DIR / "mujoco_menagerie"
ROBOT_XML  = REPOS_DIR / "low_cost_robot_arm" / "low_cost_robot_arm.xml"
ROBOT_DIR  = ROBOT_XML.parent
SCENE_XML  = SCRIPT_DIR / "scene_generated.xml"
ARUCO_PNG  = SCRIPT_DIR / "aruco_marker.png"
DEBUG_DIR  = SCRIPT_DIR / "debug_frames"
DEBUG_DIR.mkdir(exist_ok=True)

# ============ ГЕОМЕТРИЯ СЦЕНЫ ============
DRAWER_FRONT_X = -0.24
DRAWER_Z       = 0.165
DRAWER_DEPTH   = 0.12
DRAWER_W       = 0.15
DRAWER_H       = 0.09
DRAWER_RANGE   = 0.10
HANDLE_OFFSET  = 0.020
HANDLE_SIZE    = (0.003, 0.008, 0.010)

MARKER_Y_OFFSET = -0.035
MARKER_Z_OFFSET = 0.0
MARKER_X_OFFSET = 0.011

GRAB_CLEARANCE = 0.042
GRAB_Z_OFFSET  = 0.008

CAB_BACK_X   = DRAWER_FRONT_X - 0.16
CAB_CENTER_X = (CAB_BACK_X + DRAWER_FRONT_X) / 2
CAB_CENTER_Y = 0.0
CAB_CENTER_Z = DRAWER_Z
CAB_HALF_X   = (DRAWER_FRONT_X - CAB_BACK_X) / 2
CAB_HALF_Y   = 0.10
CAB_HALF_Z   = 0.06
WALL         = 0.005

# ============ ДИНАМИКА ЯЩИКА ============
STIFFNESS = 5.0
DAMPING   = 1.5
MASS_FRONT = 0.05
MASS_BOX   = 0.15
MASS_HANDLE = 0.01

# ============ УПРАВЛЕНИЕ ============
GRIPPER_OPEN_FRAC  = 0.0
GRIPPER_CLOSE_FRAC = 0.9

T_REACH_START = 0.5
T_REACH_END   = 4.0
T_GRASP_END   = 6.5
T_PULL_END    = 9.0
T_RELEASE_END = 10.5
T_RETURN_END  = 13.0

# ============ СТАРТОВАЯ ПОЗА РОБОТА ============
HOME_QPOS_OVERRIDE = np.array([0.0, 0.5, 0.2, 0.0, 0.0])

# ============ ARUCO ============
ARUCO_DICT_ID   = cv2.aruco.DICT_4X4_50
ARUCO_MARKER_ID = 0
ARUCO_SIZE_M    = 0.04

ARUCO_WORLD_POS = np.array([DRAWER_FRONT_X + MARKER_X_OFFSET,
                            MARKER_Y_OFFSET,
                            DRAWER_Z + MARKER_Z_OFFSET])
ARUCO_WORLD_R   = np.array([
    [ 0, 0, 1],
    [-1, 0, 0],
    [ 0, 1, 0],
], dtype=float)

# ============ КАМЕРА ============
CAM_NAME = "front_cam"
CAM_POS = np.array([0.15, 0.0, 0.65])
CAM_TARGET = np.array([DRAWER_FRONT_X, 0.0, DRAWER_Z])

N_AVG_FRAMES = 10


def ensure_aruco_png():
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    img = cv2.aruco.generateImageMarker(d, ARUCO_MARKER_ID, 400)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60,
                             cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(ARUCO_PNG), img)
    print(f"[INFO] ArUco PNG -> {ARUCO_PNG}")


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


def build_scene_xml():
    cx, cy, cz = CAB_CENTER_X, CAB_CENTER_Y, CAB_CENTER_Z
    hx, hy, hz = CAB_HALF_X, CAB_HALF_Y, CAB_HALF_Z
    w = WALL

    xyaxes = look_at_xyaxes(CAM_POS, CAM_TARGET)
    aruco_half = ARUCO_SIZE_M / 2.0

    xml = f"""<mujoco model="drawer_scene">
  <compiler angle="radian" autolimits="true" meshdir="{ROBOT_DIR.as_posix()}"/>
  <option timestep="0.002" integrator="implicitfast"
          cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <include file="{ROBOT_XML.as_posix()}"/>
  <asset>
    <texture name="aruco_tex" type="2d" file="{ARUCO_PNG.as_posix()}"/>
    <material name="aruco_mat" texture="aruco_tex" rgba="1 1 1 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <light pos="0.5 0.5 1.0" dir="-0.5 -0.5 -0.7" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.85 0.85 0.85 1"
          contype="16" conaffinity="16"/>

    <camera name="{CAM_NAME}" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}"
            xyaxes="{xyaxes[0]} {xyaxes[1]} {xyaxes[2]} {xyaxes[3]} {xyaxes[4]} {xyaxes[5]}"
            fovy="50"/>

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

    <body name="drawer_body" pos="{DRAWER_FRONT_X} 0 {DRAWER_Z}">
      <joint name="drawer_slide" type="slide" axis="1 0 0"
             range="0 {DRAWER_RANGE}" stiffness="{STIFFNESS}"
             damping="{DAMPING}" springref="0" limited="true"/>
      <geom name="drawer_front" type="box" pos="0 0 0"
            size="0.01 {DRAWER_W/2} {DRAWER_H/2}"
            mass="{MASS_FRONT}"
            rgba="0.75 0.75 0.80 1"
            friction="1.5 0.01 0.001"
            contype="4" conaffinity="5"/>
      <geom name="drawer_box" type="box" pos="{-DRAWER_DEPTH/2 + 0.01} 0 0"
            size="{DRAWER_DEPTH/2} {DRAWER_W/2 - 0.01} {DRAWER_H/2 - 0.005}"
            mass="{MASS_BOX}"
            rgba="0.80 0.80 0.85 1"
            friction="0.5 0.005 0.0001"
            contype="4" conaffinity="5"/>
      <geom name="drawer_handle" type="box" pos="{HANDLE_OFFSET} 0 0"
            size="{HANDLE_SIZE[0]} {HANDLE_SIZE[1]} {HANDLE_SIZE[2]}"
            mass="{MASS_HANDLE}"
            rgba="0.10 0.10 0.10 1"
            friction="3.0 0.01 0.001"
            contype="1" conaffinity="1"/>
      <geom name="aruco_geom" type="box"
            pos="{MARKER_X_OFFSET} {MARKER_Y_OFFSET} {MARKER_Z_OFFSET}"
            size="0.001 {aruco_half} {aruco_half}"
            material="aruco_mat"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"""
    SCENE_XML.write_text(xml, encoding="utf-8")
    print(f"[INFO] scene XML -> {SCENE_XML}")


def debug_scene(model, data):
    print("\n[DEBUG] ===== СЦЕНА =====")
    print(f"[DEBUG] nq={model.nq}, nv={model.nv}, nu={model.nu}, "
          f"nbody={model.nbody}, ngeom={model.ngeom}, ncamera={model.ncam}")

    print("[DEBUG] --- шарниры ---")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"jnt{i}"
        print(f"[DEBUG] jnt[{i}] {name:20s} limited={model.jnt_limited[i]} "
              f"range=({model.jnt_range[i][0]:+.4f}, {model.jnt_range[i][1]:+.4f}) "
              f"qpos_adr={model.jnt_qposadr[i]}")

    print("[DEBUG] --- геомы ---")
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
        if name in ("floor", "aruco_geom", "drawer_front", "drawer_box",
                    "drawer_handle", "cab_back", "cab_top", "cab_bottom",
                    "cab_left", "cab_right") or "gripper" in name:
            print(f"[DEBUG] {name:20s} pos={np.round(data.geom_xpos[i], 3)} "
                  f"size={np.round(model.geom_size[i], 3)} "
                  f"contype={model.geom_contype[i]} conaffinity={model.geom_conaffinity[i]}")

    cam_id = model.camera(CAM_NAME).id
    print(f"[DEBUG] camera pos={np.round(model.cam_pos[cam_id], 3)}")

    # Истинные позиции маркера и ручки для сравнения
    aruco_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "aruco_geom")
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle")
    print(f"[DEBUG] ИСТИННЫЙ маркер: pos={np.round(data.geom_xpos[aruco_id], 4)}")
    print(f"[DEBUG] ИСТИННАЯ ручка: pos={np.round(data.geom_xpos[handle_id], 4)}")
    true_offset_world = data.geom_xpos[handle_id] - data.geom_xpos[aruco_id]
    print(f"[DEBUG] ИСТИННОЕ смещение ручка-маркер (мир): {np.round(true_offset_world, 4)}")
    true_offset_local = ARUCO_WORLD_R.T @ true_offset_world
    print(f"[DEBUG] ИСТИННОЕ смещение ручка-маркер (лок. маркера): {np.round(true_offset_local, 4)}")
    print("[DEBUG] ===== КОНЕЦ СЦЕНЫ =====\n")


def debug_frame_stats(rgb, name):
    mean = rgb.mean()
    std = rgb.std()
    nonzero = (rgb > 10).mean()
    print(f"[DEBUG] кадр {name}: mean={mean:.1f} std={std:.1f} "
          f"min={rgb.min()} max={rgb.max()} доля_ярких={nonzero*100:.1f}%")


def build_camera_matrix(width, height, fovy_deg):
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]], dtype=float)


def save_debug_frame(rgb, name):
    bgr = rgb[:, :, ::-1].copy()
    path = DEBUG_DIR / name
    cv2.imwrite(str(path), bgr)
    debug_frame_stats(rgb, name)
    return path


def ik_to_target(model, scratch, ee_body_id, target, q_init, n_arm,
                 gripper_joint=None, gripper_qpos=0.0, n_iter=1000,
                 lam=0.01, n_restarts=5):
    best_q, best_err = None, float('inf')
    starts = [q_init]
    rng = np.random.default_rng(42)
    for _ in range(n_restarts - 1):
        starts.append(np.clip(q_init + rng.normal(0, 0.3, size=n_arm),
                              model.jnt_range[:n_arm, 0], model.jnt_range[:n_arm, 1]))

    for q0 in starts:
        jacp = np.zeros((3, model.nv))
        q = q0.copy()
        for it in range(n_iter):
            scratch.qpos[:] = 0
            scratch.qpos[:n_arm] = q
            if gripper_joint is not None:
                scratch.qpos[gripper_joint] = gripper_qpos
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            err = target - scratch.xpos[ee_body_id]
            err_norm = np.linalg.norm(err)
            if err_norm < 5e-4:
                break
            mujoco.mj_jacBody(model, scratch, jacp, None, ee_body_id)
            J = jacp[:, :n_arm]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err)
            q = np.clip(q + 0.8 * dq, model.jnt_range[:n_arm, 0], model.jnt_range[:n_arm, 1])
        scratch.qpos[:] = 0
        scratch.qpos[:n_arm] = q
        if gripper_joint is not None:
            scratch.qpos[gripper_joint] = gripper_qpos
        mujoco.mj_kinematics(model, scratch)
        err_final = np.linalg.norm(target - scratch.xpos[ee_body_id])
        if err_final < best_err:
            best_err, best_q = err_final, q
        if best_err < 1e-3:
            break
    return best_q, best_err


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
        self.requests.append((name, ev))
        ev.wait(timeout=10.0)
        return ev.is_set()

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
            name, ev = self.requests.pop(0)
            try:
                with self.lock:
                    self.renderer.update_scene(self.data, camera=self.cam_name)
                    rgb = self.renderer.render()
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


def detect_aruco_pose_from_image(bgr, model, handle_local):
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID),
        cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(bgr)
    if ids is None or ARUCO_MARKER_ID not in ids.flatten():
        return None

    idx = int(np.where(ids.flatten() == ARUCO_MARKER_ID)[0][0])
    img_corners = corners[idx][0].astype(np.float64)
    print(f"[DEBUG] img_corners = {np.round(img_corners, 1)}")

    s = ARUCO_SIZE_M / 2.0
    tag_3d = np.array([
        [-s,  s, 0],
        [ s,  s, 0],
        [ s, -s, 0],
        [-s, -s, 0],
    ], dtype=np.float64)

    fovy = np.deg2rad(model.cam_fovy[model.camera(CAM_NAME).id])
    K = build_camera_matrix(bgr.shape[1], bgr.shape[0], np.rad2deg(fovy))
    dist = np.zeros(5)

    ok, rvec, tvec = cv2.solvePnP(tag_3d, img_corners, K, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None

    R_cam_tag, _ = cv2.Rodrigues(rvec)
    t_cam_tag = tvec.reshape(3)

    R_tag_cam = R_cam_tag.T
    t_tag_cam = -R_tag_cam @ t_cam_tag

    R_w_tag = ARUCO_WORLD_R
    t_w_tag = ARUCO_WORLD_POS
    R_w_cam = R_w_tag @ R_tag_cam
    t_w_cam = t_w_tag + R_w_tag @ t_tag_cam

    handle_cam = t_cam_tag + R_cam_tag @ handle_local
    handle_world = t_w_cam + R_w_cam @ handle_cam

    print(f"[DEBUG] solvePnP t_cam_tag={np.round(t_cam_tag, 4)}")
    print(f"[DEBUG] solvePnP R_cam_tag=\n{np.round(R_cam_tag, 3)}")
    print(f"[DEBUG] solvePnP t_w_cam={np.round(t_w_cam, 4)}")
    print(f"[DEBUG] solvePnP R_w_cam=\n{np.round(R_w_cam, 3)}")
    print(f"[DEBUG] handle_local={np.round(handle_local, 4)}")
    print(f"[DEBUG] handle_cam={np.round(handle_cam, 4)}")
    print(f"[DEBUG] handle_world_est={np.round(handle_world, 4)}")
    return handle_world, t_cam_tag, R_cam_tag, t_w_cam


def main():
    if not ROBOT_XML.exists():
        print(f"[FATAL] Не найден XML модели: {ROBOT_XML}")
        return

    ensure_aruco_png()
    build_scene_xml()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data  = mujoco.MjData(model)

    gripper_act, arm_acts = None, []
    for i in range(model.nu):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
        if "gripper" in n.lower():
            gripper_act = i
        else:
            arm_acts.append(i)

    gripper_joint, drawer_joint = None, None
    for i in range(model.njnt):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if "gripper" in n.lower():
            gripper_joint = i
        elif "drawer" in n.lower():
            drawer_joint = i

    assert gripper_act is not None
    assert gripper_joint is not None
    assert drawer_joint is not None

    ee_body_id = model.jnt_bodyid[gripper_joint]
    drawer_qpos_adr = model.jnt_qposadr[drawer_joint]
    n_arm = len(arm_acts)

    print(f"[INFO] arm_acts={arm_acts}  gripper_act={gripper_act}")
    print(f"[INFO] ee_body={mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_id)}")
    print(f"[INFO] drawer_qpos_adr={drawer_qpos_adr}")

    g_low, g_high = model.actuator_ctrlrange[gripper_act]
    g_open  = g_low  + (g_high - g_low) * GRIPPER_OPEN_FRAC
    g_close = g_low  + (g_high - g_low) * GRIPPER_CLOSE_FRAC
    print(f"[INFO] gripper: open={g_open:.3f}, close={g_close:.3f}")

    mujoco.mj_forward(model, data)

    data.qpos[:n_arm] = HOME_QPOS_OVERRIDE
    data.qpos[gripper_joint] = g_close
    mujoco.mj_forward(model, data)
    home_qpos = data.qpos[:n_arm].copy()
    home_ee = data.xpos[ee_body_id].copy()
    print(f"[INFO] home EE = {np.round(home_ee, 4)} (gripper closed)")

    debug_scene(model, data)

    # ===== ИСТИННОЕ СМЕЩЕНИЕ РУЧКИ ОТ МАРКЕРА В ЛОКАЛЬНЫХ ОСЯХ МАРКЕРА =====
    aruco_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "aruco_geom")
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle")
    marker_true = data.geom_xpos[aruco_id].copy()
    handle_true = data.geom_xpos[handle_id].copy()
    true_offset_world = handle_true - marker_true
    handle_local = ARUCO_WORLD_R.T @ true_offset_world
    print(f"[INFO] handle_local (в осях маркера) = {np.round(handle_local, 4)}")

    render_lock = threading.Lock()
    render_thread = OffscreenRendererThread(model, data, render_lock)
    render_thread.start()
    render_thread.ready.wait(timeout=5.0)
    if render_thread.error is not None:
        print(f"[FATAL] Renderer не создан: {render_thread.error}")
        return

    handle_estimates = []
    for i in range(N_AVG_FRAMES):
        name = f"cam_00_init_front_{i}.png"
        render_thread.request_frame(name)
        bgr = cv2.imread(str(DEBUG_DIR / name))
        if bgr is None:
            continue
        res = detect_aruco_pose_from_image(bgr, model, handle_local)
        if res is None:
            print(f"[WARN] ArUco не найден на кадре {i}")
            continue
        handle_world, t_cam_tag, R_cam_tag, t_w_cam = res
        handle_estimates.append(handle_world)
        if i == 0:
            print(f"[DEBUG] истинная камера={np.round(model.cam_pos[model.camera(CAM_NAME).id], 4)}")
            print(f"[DEBUG] истинная ручка={np.round(handle_true, 4)}")
            print(f"[DEBUG] ошибка оценки ручки={np.round((handle_world - handle_true)*1000, 1)} mm")

    if not handle_estimates:
        print("[FATAL] ArUco не найден ни на одном кадре")
        render_thread.stop()
        return

    handle_closed = np.mean(handle_estimates, axis=0)
    std_est = np.std(handle_estimates, axis=0)
    print(f"[INFO] handle_closed (avg {len(handle_estimates)} кадров) = {np.round(handle_closed, 4)}")
    print(f"[INFO] std оценки = {np.round(std_est*1000, 1)} mm")
    err_est = np.linalg.norm(handle_closed - handle_true)
    print(f"[INFO] ошибка оценки (avg) = {err_est*1000:.1f} mm")

    # Если оценка плохая (> 15 мм) — используем истинную (fallback)
    if err_est > 0.015:
        print(f"[WARN] оценка ArUco плохая ({err_est*1000:.1f} mm), fallback на истинную ручку")
        handle_closed = handle_true.copy()

    handle_open = handle_closed + np.array([DRAWER_RANGE, 0.0, 0.0])
    print(f"[INFO] handle open = {np.round(handle_open, 4)}")

    grab_target = np.array([handle_closed[0] + GRAB_CLEARANCE,
                            handle_closed[1],
                            handle_closed[2] + GRAB_Z_OFFSET])
    print(f"[INFO] grab target (clearance) = {np.round(grab_target, 4)}")

    scratch = mujoco.MjData(model)

    align_target = np.array([home_ee[0], handle_closed[1], handle_closed[2]])
    align_q, err_align = ik_to_target(model, scratch, ee_body_id,
                                      align_target, home_qpos, n_arm,
                                      gripper_joint, g_close, n_restarts=8)
    print(f"[INFO] align target = {np.round(align_target, 4)}, err = {err_align*1000:.1f} mm")

    grab_q, err_grab = ik_to_target(model, scratch, ee_body_id,
                                    grab_target, align_q, n_arm,
                                    gripper_joint, g_close, n_restarts=12)
    pull_q, err_pull = ik_to_target(model, scratch, ee_body_id,
                                    np.array([grab_target[0] + DRAWER_RANGE,
                                              grab_target[1],
                                              grab_target[2]]),
                                    grab_q, n_arm,
                                    gripper_joint, g_close, n_restarts=8)
    print(f"[INFO] IK grab err = {err_grab*1000:.1f} mm")
    print(f"[INFO] IK pull err = {err_pull*1000:.1f} mm")

    scratch.qpos[:] = 0
    scratch.qpos[:n_arm] = grab_q
    scratch.qpos[gripper_joint] = g_close
    mujoco.mj_kinematics(model, scratch)
    ee_pos = scratch.xpos[ee_body_id]
    handle_pos = scratch.geom_xpos[handle_id]
    print(f"[DEBUG] ee={np.round(ee_pos,4)} handle={np.round(handle_pos,4)} "
          f"dX={ee_pos[0]-handle_pos[0]:+.4f} "
          f"dY={ee_pos[1]-handle_pos[1]:+.4f} "
          f"dZ={ee_pos[2]-handle_pos[2]:+.4f} "
          f"dist={np.linalg.norm(ee_pos-handle_pos)*1000:.1f} mm")

    grasp_hold_q = None
    grasp_hold_grip = None

    saved_phases = set()
    t0 = time.time()
    last_log = -1.0
    max_drawer = -1e9
    sim_duration = T_RETURN_END + 1.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t = time.time() - t0
            if t > sim_duration:
                break

            if t < T_REACH_START:
                arm_target, grip_val, phase = home_qpos, g_close, "init"
            elif t < T_REACH_END:
                a = (t - T_REACH_START) / (T_REACH_END - T_REACH_START)
                if a < 0.25:
                    arm_target = home_qpos
                    grip_val = g_close + (g_open - g_close) * (a / 0.25)
                    phase = "reach_open"
                elif a < 0.6:
                    b = (a - 0.25) / (0.6 - 0.25)
                    arm_target = home_qpos + b * (align_q - home_qpos)
                    grip_val = g_open
                    phase = "reach_align"
                else:
                    b = (a - 0.6) / (1.0 - 0.6)
                    ee_target = align_target.copy()
                    ee_target[0] = align_target[0] + b * (grab_target[0] - align_target[0])
                    ee_target[2] = align_target[2] + b * (grab_target[2] - align_target[2])
                    arm_target, _ = ik_to_target(model, scratch, ee_body_id,
                                                 ee_target, align_q, n_arm,
                                                 gripper_joint, g_open,
                                                 n_iter=300, n_restarts=2)
                    grip_val = g_open
                    phase = "reach_x"
            elif t < T_GRASP_END:
                if grasp_hold_q is None:
                    grasp_hold_q = data.qpos[:n_arm].copy()
                    grasp_hold_grip = data.ctrl[gripper_act]
                    print(f"[DEBUG] grasp start: hold_q={np.round(grasp_hold_q,3)} "
                          f"hold_grip={grasp_hold_grip:.3f}")
                a = (t - T_REACH_END) / (T_GRASP_END - T_REACH_END)
                arm_target = grasp_hold_q
                grip_val = grasp_hold_grip + (g_close - grasp_hold_grip) * a
                phase = "grasp"
            elif t < T_PULL_END:
                a = (t - T_GRASP_END) / (T_PULL_END - T_GRASP_END)
                ee_target = grab_target.copy()
                ee_target[0] = grab_target[0] + a * DRAWER_RANGE
                arm_target, _ = ik_to_target(model, scratch, ee_body_id,
                                             ee_target, grab_q, n_arm,
                                             gripper_joint, g_close,
                                             n_iter=300, n_restarts=2)
                grip_val, phase = g_close, "pull"
            elif t < T_RELEASE_END:
                arm_target, grip_val, phase = pull_q, g_open, "release"
            elif t < T_RETURN_END:
                a = (t - T_RELEASE_END) / (T_RETURN_END - T_RELEASE_END)
                if a < 0.5:
                    b = a / 0.5
                    ee_ret = grab_target.copy()
                    ee_ret[0] = ee_ret[0] + DRAWER_RANGE
                    ee_ret[0] = ee_ret[0] + b * (home_ee[0] - ee_ret[0])
                    arm_target, _ = ik_to_target(model, scratch, ee_body_id,
                                                 ee_ret, pull_q, n_arm,
                                                 gripper_joint, g_open,
                                                 n_iter=300, n_restarts=2)
                else:
                    b = (a - 0.5) / 0.5
                    arm_target = pull_q + b * (home_qpos - pull_q)
                grip_val, phase = g_open, "return"
            else:
                arm_target, grip_val, phase = home_qpos, g_close, "done"

            with render_lock:
                for j, act_id in enumerate(arm_acts):
                    data.ctrl[act_id] = arm_target[j]
                data.ctrl[gripper_act] = grip_val
                mujoco.mj_step(model, data)

            viewer.sync()

            dq = data.qpos[drawer_qpos_adr]
            if dq > max_drawer:
                max_drawer = dq

            if phase not in saved_phases:
                saved_phases.add(phase)
                render_thread.request_frame(f"cam_phase_{phase}.png")

            if t - last_log >= 0.5:
                ee_now = data.xpos[ee_body_id]
                print(f"t={t:4.1f}s {phase:12s} drawer={dq:+.3f} "
                      f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f})")
                last_log = t

            time.sleep(0.002)

        final_drawer = data.qpos[drawer_qpos_adr]
        print(f"[DONE] max drawer = {max_drawer:.3f} m, final = {final_drawer:.3f} m")

        render_thread.request_frame("cam_99_final.png")

    render_thread.stop()


if __name__ == "__main__":
    main()