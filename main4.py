"""
Симуляция: манипулятор Koch открывает 4 подпружиненных ящика шкафа
(2 колонки × 2 ряда) по очереди: слева направо, сверху вниз.

Всё в одном непрерывном рендере (одно окно viewer).
Подход к каждой ручке:
  - reach_align: выравнивание по Y/Z (становимся напротив ручки)
  - reach_x: движение строго по X к ручке (с зазором)
  - grasp: плавное закрытие клешни (рука заморожена)
  - pull: вытягивание по X
  - release: открытие клешни
  - return: отъезд по X, затем возврат в home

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
DEBUG_DIR  = SCRIPT_DIR / "debug_frames"
DEBUG_DIR.mkdir(exist_ok=True)

# ============ ГЕОМЕТРИЯ ============
DRAWER_W       = 0.11
DRAWER_H       = 0.065
DRAWER_DEPTH   = 0.12
DRAWER_RANGE   = 0.09
HANDLE_OFFSET  = 0.020
HANDLE_SIZE    = (0.003, 0.008, 0.008)

DRAWER_X = -0.24
COL_YS = [ +0.065, -0.065 ]
ROW_ZS = [ 0.200, 0.115 ]
DRAWER_ORDER = [
    ("tl", COL_YS[0], ROW_ZS[0]),
    ("tr", COL_YS[1], ROW_ZS[0]),
    ("bl", COL_YS[0], ROW_ZS[1]),
    ("br", COL_YS[1], ROW_ZS[1]),
]

CAB_HALF_Y = 0.13
CAB_HALF_Z = 0.085
CAB_CENTER_Y = 0.0
CAB_CENTER_Z = 0.1575
CAB_BACK_X = DRAWER_X - 0.16
CAB_HALF_X = (DRAWER_X - CAB_BACK_X) / 2
CAB_CENTER_X = (DRAWER_X + CAB_BACK_X) / 2
WALL = 0.005

# ============ ДИНАМИКА ============
STIFFNESS = 5.0
DAMPING   = 1.5
MASS_FRONT = 0.05
MASS_BOX   = 0.12
MASS_HANDLE = 0.01

# ============ УПРАВЛЕНИЕ ============
GRIPPER_OPEN_FRAC  = 0.0
GRIPPER_CLOSE_FRAC = 0.9

# Тайминги одного ящика (сек)
T_REACH_START = 0.5
T_REACH_END   = 4.0
T_GRASP_END   = 6.5
T_PULL_END    = 9.0
T_RELEASE_END = 10.5
T_RETURN_END  = 13.0
CYCLE_DURATION = T_RETURN_END + 0.5

HOME_QPOS_OVERRIDE = np.array([0.0, 0.5, 0.2, 0.0, 0.0])

# ============ ARUCO ============
ARUCO_DICT_ID   = cv2.aruco.DICT_4X4_50
ARUCO_SIZE_M    = 0.045
MARKER_Y_OFFSET = -0.030
MARKER_Z_OFFSET = 0.0
MARKER_X_OFFSET = 0.011

GRAB_CLEARANCE = 0.042
GRAB_Z_OFFSET  = 0.008

# ============ КАМЕРА ============
CAM_NAME = "front_cam"
CAM_POS = np.array([0.25, 0.0, 0.45])
CAM_TARGET = np.array([DRAWER_X, 0.0, CAB_CENTER_Z])

N_AVG_FRAMES = 5


def ensure_aruco_png():
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    for mid in range(len(DRAWER_ORDER)):
        img = cv2.aruco.generateImageMarker(d, mid, 400)
        img = cv2.copyMakeBorder(img, 60, 60, 60, 60,
                                 cv2.BORDER_CONSTANT, value=255)
        p = SCRIPT_DIR / f"aruco_marker_{mid}.png"
        cv2.imwrite(str(p), img)
        print(f"[INFO] ArUco PNG id={mid} -> {p}")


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

    assets = ""
    for mid in range(len(DRAWER_ORDER)):
        assets += f'    <texture name="aruco_tex_{mid}" type="2d" file="{(SCRIPT_DIR / f"aruco_marker_{mid}.png").as_posix()}"/>\n'
        assets += f'    <material name="aruco_mat_{mid}" texture="aruco_tex_{mid}" rgba="1 1 1 1"/>\n'

    drawers_xml = ""
    for mid, (name, y, z) in enumerate(DRAWER_ORDER):
        drawers_xml += f"""
    <body name="drawer_{name}" pos="{DRAWER_X} {y} {z}">
      <joint name="drawer_slide_{name}" type="slide" axis="1 0 0"
             range="0 {DRAWER_RANGE}" stiffness="{STIFFNESS}"
             damping="{DAMPING}" springref="0" limited="true"/>
      <geom name="drawer_front_{name}" type="box" pos="0 0 0"
            size="0.01 {DRAWER_W/2} {DRAWER_H/2}"
            mass="{MASS_FRONT}" rgba="0.75 0.75 0.80 1"
            friction="1.5 0.01 0.001" contype="4" conaffinity="5"/>
      <geom name="drawer_box_{name}" type="box" pos="{-DRAWER_DEPTH/2 + 0.01} 0 0"
            size="{DRAWER_DEPTH/2} {DRAWER_W/2 - 0.01} {DRAWER_H/2 - 0.005}"
            mass="{MASS_BOX}" rgba="0.80 0.80 0.85 1"
            friction="0.5 0.005 0.0001" contype="4" conaffinity="5"/>
      <geom name="handle_{name}" type="box" pos="{HANDLE_OFFSET} 0 0"
            size="{HANDLE_SIZE[0]} {HANDLE_SIZE[1]} {HANDLE_SIZE[2]}"
            mass="{MASS_HANDLE}" rgba="0.10 0.10 0.10 1"
            friction="3.0 0.01 0.001" contype="1" conaffinity="1"/>
      <geom name="aruco_{name}" type="box"
            pos="{MARKER_X_OFFSET} {MARKER_Y_OFFSET} {MARKER_Z_OFFSET}"
            size="0.001 {aruco_half} {aruco_half}"
            material="aruco_mat_{mid}" contype="0" conaffinity="0"/>
    </body>
"""
    xml = f"""<mujoco model="drawer_scene">
  <compiler angle="radian" autolimits="true" meshdir="{ROBOT_DIR.as_posix()}"/>
  <option timestep="0.002" integrator="implicitfast"
          cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <include file="{ROBOT_XML.as_posix()}"/>
  <asset>
{assets}  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <light pos="0.5 0.5 1.0" dir="-0.5 -0.5 -0.7" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.85 0.85 0.85 1"
          contype="16" conaffinity="16"/>

    <camera name="{CAM_NAME}" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}"
            xyaxes="{xyaxes[0]} {xyaxes[1]} {xyaxes[2]} {xyaxes[3]} {xyaxes[4]} {xyaxes[5]}"
            fovy="80"/>

    <body name="cabinet" pos="0 0 0">
      <geom name="cab_back" type="box" pos="{cx - hx + w} {cy} {cz}"
            size="{w} {hy} {hz}" rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_top" type="box" pos="{cx} {cy} {cz + hz - w}"
            size="{hx} {hy} {w}" rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_bottom" type="box" pos="{cx} {cy} {cz - hz + w}"
            size="{hx} {hy} {w}" rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_left" type="box" pos="{cx} {cy + hy - w} {cz}"
            size="{hx} {w} {hz}" rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
      <geom name="cab_right" type="box" pos="{cx} {cy - hy + w} {cz}"
            size="{hx} {w} {hz}" rgba="0.55 0.35 0.20 1" contype="2" conaffinity="2"/>
    </body>
{drawers_xml}  </worldbody>
</mujoco>"""
    SCENE_XML.write_text(xml, encoding="utf-8")
    print(f"[INFO] scene XML -> {SCENE_XML}")


def debug_scene(model, data):
    print("\n[DEBUG] ===== СЦЕНА =====")
    print(f"[DEBUG] nq={model.nq}, nv={model.nv}, nu={model.nu}, "
          f"nbody={model.nbody}, ngeom={model.ngeom}, ncamera={model.ncam}")
    cam_id = model.camera(CAM_NAME).id
    print(f"[DEBUG] camera pos={np.round(model.cam_pos[cam_id], 3)}")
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


def detect_aruco_pose_from_image(bgr, model, target_id, handle_local,
                                 world_pos, world_r):
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID),
        cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(bgr)
    if ids is None or target_id not in ids.flatten():
        return None
    idx = int(np.where(ids.flatten() == target_id)[0][0])
    img_corners = corners[idx][0].astype(np.float64)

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
    R_w_tag = world_r
    t_w_tag = world_pos
    R_w_cam = R_w_tag @ R_tag_cam
    t_w_cam = t_w_tag + R_w_tag @ t_tag_cam
    handle_cam = t_cam_tag + R_cam_tag @ handle_local
    handle_world = t_w_cam + R_w_cam @ handle_cam
    return handle_world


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

    gripper_joint = None
    for i in range(model.njnt):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if "gripper" in n.lower():
            gripper_joint = i
            break

    assert gripper_act is not None and gripper_joint is not None
    ee_body_id = model.jnt_bodyid[gripper_joint]
    n_arm = len(arm_acts)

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
    print(f"[INFO] home EE = {np.round(home_ee, 4)}")

    debug_scene(model, data)

    render_lock = threading.Lock()
    render_thread = OffscreenRendererThread(model, data, render_lock)
    render_thread.start()
    render_thread.ready.wait(timeout=5.0)
    if render_thread.error is not None:
        print(f"[FATAL] Renderer не создан: {render_thread.error}")
        return

    scratch = mujoco.MjData(model)

    # ===== ДЕТЕКЦИЯ ВСЕХ ЯЩИКОВ СРАЗУ (по одному кадру) =====
    render_thread.request_frame("cam_all_init.png")
    bgr_all = cv2.imread(str(DEBUG_DIR / "cam_all_init.png"))
    if bgr_all is None:
        print("[FATAL] не удалось прочитать cam_all_init.png")
        render_thread.stop()
        return

    drawer_targets = {}
    for d_idx, (d_name, d_y, d_z) in enumerate(DRAWER_ORDER):
        aruco_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"aruco_{d_name}")
        handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"handle_{d_name}")
        marker_true = data.geom_xpos[aruco_id].copy()
        handle_true = data.geom_xpos[handle_id].copy()
        ARUCO_WORLD_POS = marker_true.copy()
        ARUCO_WORLD_R = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], dtype=float)
        true_offset_world = handle_true - marker_true
        handle_local = ARUCO_WORLD_R.T @ true_offset_world

        estimates = []
        for i in range(N_AVG_FRAMES):
            hw = detect_aruco_pose_from_image(bgr_all, model, d_idx, handle_local,
                                              ARUCO_WORLD_POS, ARUCO_WORLD_R)
            if hw is not None:
                estimates.append(hw)
        if not estimates:
            print(f"[WARN] маркер {d_idx} ({d_name}) не найден, fallback на истинную ручку")
            handle_closed = handle_true.copy()
        else:
            handle_closed = np.mean(estimates, axis=0)
            err_est = np.linalg.norm(handle_closed - handle_true)
            print(f"[INFO] ящик {d_name}: handle_closed={np.round(handle_closed,4)} "
                  f"ошибка={err_est*1000:.1f} мм")
            if err_est > 0.015:
                print(f"[WARN] оценка плохая для {d_name}, fallback")
                handle_closed = handle_true.copy()

        grab_target = np.array([handle_closed[0] + GRAB_CLEARANCE,
                                handle_closed[1],
                                handle_closed[2] + GRAB_Z_OFFSET])
        align_target = np.array([home_ee[0], handle_closed[1], handle_closed[2]])
        pull_target = grab_target + np.array([DRAWER_RANGE, 0, 0])

        align_q, err_align = ik_to_target(model, scratch, ee_body_id,
                                          align_target, home_qpos, n_arm,
                                          gripper_joint, g_close, n_restarts=8)
        grab_q, err_grab = ik_to_target(model, scratch, ee_body_id,
                                        grab_target, align_q, n_arm,
                                        gripper_joint, g_close, n_restarts=12)
        pull_q, err_pull = ik_to_target(model, scratch, ee_body_id,
                                        pull_target, grab_q, n_arm,
                                        gripper_joint, g_close, n_restarts=8)
        print(f"[INFO] {d_name}: IK align={err_align*1000:.1f} "
              f"grab={err_grab*1000:.1f} pull={err_pull*1000:.1f} мм")

        drawer_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                         f"drawer_slide_{d_name}")
        drawer_qpos_adr = model.jnt_qposadr[drawer_joint]

        drawer_targets[d_name] = dict(
            handle_closed=handle_closed,
            grab_target=grab_target,
            align_target=align_target,
            pull_target=pull_target,
            align_q=align_q,
            grab_q=grab_q,
            pull_q=pull_q,
            drawer_qpos_adr=drawer_qpos_adr,
        )

    # ===== ОДИН НЕПРЕРЫВНЫЙ ЦИКЛ ПО ВСЕМ ЯЩИКАМ =====
    total_duration = CYCLE_DURATION * len(DRAWER_ORDER) + 1.0
    saved_phases = set()
    t0 = time.time()
    last_log = -1.0
    results = {}
    current_drawer = None
    grasp_hold_q = None
    grasp_hold_grip = None

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t = time.time() - t0
            if t > total_duration:
                break

            # Определяем, какой ящик сейчас
            d_idx = min(int(t // CYCLE_DURATION), len(DRAWER_ORDER) - 1)
            d_name, d_y, d_z = DRAWER_ORDER[d_idx]
            t_local = t - d_idx * CYCLE_DURATION

            if current_drawer != d_name:
                current_drawer = d_name
                grasp_hold_q = None
                grasp_hold_grip = None
                print(f"\n========== ЯЩИК {d_idx}: {d_name} ==========")

            dt = drawer_targets[d_name]
            align_q = dt["align_q"]
            grab_q = dt["grab_q"]
            pull_q = dt["pull_q"]
            align_target = dt["align_target"]
            grab_target = dt["grab_target"]
            pull_target = dt["pull_target"]
            drawer_qpos_adr = dt["drawer_qpos_adr"]

            if t_local < T_REACH_START:
                arm_target, grip_val, phase = home_qpos, g_close, "init"
            elif t_local < T_REACH_END:
                a = (t_local - T_REACH_START) / (T_REACH_END - T_REACH_START)
                if a < 0.25:
                    arm_target = home_qpos
                    grip_val = g_close + (g_open - g_close) * (a / 0.25)
                    phase = "reach_open"
                elif a < 0.6:
                    # ВЫРАВНИВАНИЕ ПО Y/Z: ee остаётся на X home
                    b = (a - 0.25) / (0.6 - 0.25)
                    arm_target = home_qpos + b * (align_q - home_qpos)
                    grip_val = g_open
                    phase = "reach_align"
                else:
                    # ДВИЖЕНИЕ СТРОГО ПО X
                    b = (a - 0.6) / (1.0 - 0.6)
                    ee_target = align_target.copy()
                    ee_target[0] = align_target[0] + b * (grab_target[0] - align_target[0])
                    arm_target, _ = ik_to_target(model, scratch, ee_body_id,
                                                 ee_target, align_q, n_arm,
                                                 gripper_joint, g_open,
                                                 n_iter=300, n_restarts=2)
                    grip_val = g_open
                    phase = "reach_x"
            elif t_local < T_GRASP_END:
                if grasp_hold_q is None:
                    grasp_hold_q = data.qpos[:n_arm].copy()
                    grasp_hold_grip = data.ctrl[gripper_act]
                a = (t_local - T_REACH_END) / (T_GRASP_END - T_REACH_END)
                arm_target = grasp_hold_q
                grip_val = grasp_hold_grip + (g_close - grasp_hold_grip) * a
                phase = "grasp"
            elif t_local < T_PULL_END:
                a = (t_local - T_GRASP_END) / (T_PULL_END - T_GRASP_END)
                ee_target = grab_target.copy()
                ee_target[0] = grab_target[0] + a * DRAWER_RANGE
                arm_target, _ = ik_to_target(model, scratch, ee_body_id,
                                             ee_target, grab_q, n_arm,
                                             gripper_joint, g_close,
                                             n_iter=300, n_restarts=2)
                grip_val, phase = g_close, "pull"
            elif t_local < T_RELEASE_END:
                arm_target, grip_val, phase = pull_q, g_open, "release"
            elif t_local < T_RETURN_END:
                a = (t_local - T_RELEASE_END) / (T_RETURN_END - T_RELEASE_END)
                if a < 0.5:
                    b = a / 0.5
                    ee_ret = pull_target.copy()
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
            if d_name not in results or dq > results[d_name]:
                results[d_name] = dq

            key = (d_name, phase)
            if key not in saved_phases:
                saved_phases.add(key)
                render_thread.request_frame(f"cam_{d_name}_{phase}.png")

            if t - last_log >= 0.5:
                ee_now = data.xpos[ee_body_id]
                print(f"t={t:5.1f}s [{d_name}] {phase:12s} "
                      f"drawer={dq:+.3f} "
                      f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f})")
                last_log = t

            time.sleep(0.002)

        render_thread.request_frame("cam_99_final.png")

    print("\n========== ИТОГИ ==========")
    for name, mx in results.items():
        print(f"  {name}: max drawer = {mx:.3f} m")
    render_thread.stop()


if __name__ == "__main__":
    main()