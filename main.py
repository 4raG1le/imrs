"""
Симуляция: манипулятор Koch (low_cost_robot_arm) открывает подпружиненный
ящик шкафа. Шкаф — статичный, с полостями; ящик — на slide-шарнире с
возвратной пружиной. При отпускании ящик сам задвигается.

Запуск:
    python main.py
"""
import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path
import time

# ============ ПУТИ ============
SCRIPT_DIR = Path(__file__).parent.resolve()
REPOS_DIR  = SCRIPT_DIR / "mujoco_menagerie"
ROBOT_XML  = REPOS_DIR / "low_cost_robot_arm" / "low_cost_robot_arm.xml"
ROBOT_DIR  = ROBOT_XML.parent
ASSETS_DIR = ROBOT_DIR / "assets"
SCENE_XML  = SCRIPT_DIR / "scene_generated.xml"

# ============ ГЕОМЕТРИЯ СЦЕНЫ (мировые координаты, метры) ============
# Робот стоит в (0,0,0), тянется в -X. Шкаф стоит перед ним.
DRAWER_FRONT_X = -0.25     # X передней панели ящика в закрытом положении
DRAWER_Z       = 0.165     # высота центра ящика
DRAWER_DEPTH   = 0.12      # глубина самого ящика (короба)
DRAWER_W       = 0.15      # ширина ящика
DRAWER_H       = 0.09      # высота ящика
DRAWER_RANGE   = 0.08      # максимальный ход (8 см)
HANDLE_OFFSET  = 0.015     # вылет ручки от передней панели
HANDLE_SIZE    = (0.003, 0.008, 0.010)  # полуразмеры (6мм x 16мм x 20мм)

CAB_BACK_X   = DRAWER_FRONT_X - 0.16   # задняя стенка шкафа (внутренняя)
CAB_CENTER_X = (CAB_BACK_X + DRAWER_FRONT_X) / 2
CAB_CENTER_Y = 0.0
CAB_CENTER_Z = DRAWER_Z
CAB_HALF_X   = (DRAWER_FRONT_X - CAB_BACK_X) / 2   # половина глубины
CAB_HALF_Y   = 0.10
CAB_HALF_Z   = 0.06
WALL         = 0.005

# ============ ДИНАМИКА ЯЩИКА ============
STIFFNESS = 15.0    # Н/м — возвратная пружина
DAMPING   = 2.5     # Н·с/м — вязкое демпфирование
MASS_FRONT = 0.05
MASS_BOX   = 0.15
MASS_HANDLE = 0.01

# ============ УПРАВЛЕНИЕ ============
# Гриппер Koch: ctrlrange [-1.6, 0.032]. -1.6 = открыт, 0.032 = закрыт.
GRIPPER_OPEN_FRAC  = 0.0
GRIPPER_CLOSE_FRAC = 1.0

# Тайминги (секунды)
T_REACH_START = 0.5
T_REACH_END   = 2.0
T_GRASP_END   = 3.0
T_PULL_END    = 5.0
T_RELEASE_END = 6.0
T_RETURN_END  = 8.0


# ============ СЦЕНА ============
def build_scene_xml():
    cx, cy, cz = CAB_CENTER_X, CAB_CENTER_Y, CAB_CENTER_Z
    hx, hy, hz = CAB_HALF_X, CAB_HALF_Y, CAB_HALF_Z
    w = WALL

    xml = f"""<mujoco model="drawer_scene">
  <compiler angle="radian" autolimits="true" meshdir="{ROBOT_DIR.as_posix()}"/>
  <option timestep="0.002" integrator="implicitfast"
          cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <include file="{ROBOT_XML.as_posix()}"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.85 0.85 0.85 1"/>

    <!-- === ШКАФ (статичный, декоративный, без коллизий) === -->
    <body name="cabinet" pos="0 0 0">
      <geom name="cab_back" type="box"
            pos="{cx - hx + w} {cy} {cz}"
            size="{w} {hy} {hz}"
            rgba="0.55 0.35 0.20 1" contype="0" conaffinity="0"/>
      <geom name="cab_top" type="box"
            pos="{cx} {cy} {cz + hz - w}"
            size="{hx} {hy} {w}"
            rgba="0.55 0.35 0.20 1" contype="0" conaffinity="0"/>
      <geom name="cab_bottom" type="box"
            pos="{cx} {cy} {cz - hz + w}"
            size="{hx} {hy} {w}"
            rgba="0.55 0.35 0.20 1" contype="0" conaffinity="0"/>
      <geom name="cab_left" type="box"
            pos="{cx} {cy + hy - w} {cz}"
            size="{hx} {w} {hz}"
            rgba="0.55 0.35 0.20 1" contype="0" conaffinity="0"/>
      <geom name="cab_right" type="box"
            pos="{cx} {cy - hy + w} {cz}"
            size="{hx} {w} {hz}"
            rgba="0.55 0.35 0.20 1" contype="0" conaffinity="0"/>
    </body>

    <!-- === ЯЩИК (динамический, на slide-шарнире) === -->
    <body name="drawer_body" pos="{DRAWER_FRONT_X} 0 {DRAWER_Z}">
      <joint name="drawer_slide" type="slide" axis="1 0 0"
             range="0 {DRAWER_RANGE}" stiffness="{STIFFNESS}"
             damping="{DAMPING}" springref="0" limited="true"/>
      <!-- передняя панель -->
      <geom name="drawer_front" type="box" pos="0 0 0"
            size="0.01 {DRAWER_W/2} {DRAWER_H/2}"
            mass="{MASS_FRONT}"
            rgba="0.75 0.75 0.80 1"
            friction="1.5 0.01 0.001"/>
      <!-- короб ящика -->
      <geom name="drawer_box" type="box" pos="{-DRAWER_DEPTH/2 + 0.01} 0 0"
            size="{DRAWER_DEPTH/2} {DRAWER_W/2 - 0.01} {DRAWER_H/2 - 0.005}"
            mass="{MASS_BOX}"
            rgba="0.80 0.80 0.85 1"
            friction="0.5 0.005 0.0001"/>
      <!-- ручка -->
      <geom name="drawer_handle" type="box" pos="{HANDLE_OFFSET} 0 0"
            size="{HANDLE_SIZE[0]} {HANDLE_SIZE[1]} {HANDLE_SIZE[2]}"
            mass="{MASS_HANDLE}"
            rgba="0.10 0.10 0.10 1"
            friction="3.0 0.01 0.001"/>
    </body>
  </worldbody>
</mujoco>"""
    SCENE_XML.write_text(xml, encoding="utf-8")


# ============ IK ============
def ik_to_target(model, scratch, ee_body_id, target, q_init, n_arm,
                 gripper_joint=None, gripper_qpos=0.0, n_iter=150):
    """DLS IK: подбирает первые n_arm суставов, чтобы ee_body попал в target."""
    jacp = np.zeros((3, model.nv))
    q = q_init.copy()

    for _ in range(n_iter):
        scratch.qpos[:] = 0
        scratch.qpos[:n_arm] = q
        if gripper_joint is not None:
            scratch.qpos[gripper_joint] = gripper_qpos
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)

        err = target - scratch.xpos[ee_body_id]
        if np.linalg.norm(err) < 5e-4:
            break

        mujoco.mj_jacBody(model, scratch, jacp, None, ee_body_id)
        J = jacp[:, :n_arm]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.05 * np.eye(3), err)
        q = np.clip(q + dq, model.jnt_range[:n_arm, 0], model.jnt_range[:n_arm, 1])

    scratch.qpos[:] = 0
    scratch.qpos[:n_arm] = q
    if gripper_joint is not None:
        scratch.qpos[gripper_joint] = gripper_qpos
    mujoco.mj_kinematics(model, scratch)
    err_final = np.linalg.norm(target - scratch.xpos[ee_body_id])
    return q, err_final


# ============ MAIN ============
def main():
    if not ROBOT_XML.exists():
        print(f"[FATAL] Не найден XML модели: {ROBOT_XML}")
        return

    build_scene_xml()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data  = mujoco.MjData(model)

    # --- индексы актуаторов ---
    gripper_act, arm_acts = None, []
    for i in range(model.nu):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
        if "gripper" in n.lower():
            gripper_act = i
        else:
            arm_acts.append(i)

    # --- индексы шарниров ---
    gripper_joint, drawer_joint = None, None
    for i in range(model.njnt):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if "gripper" in n.lower():
            gripper_joint = i
        elif "drawer" in n.lower():
            drawer_joint = i

    ee_body_id = model.jnt_bodyid[gripper_joint] if gripper_joint is not None else model.nbody - 1
    drawer_qpos_adr = model.jnt_qposadr[drawer_joint] if drawer_joint is not None else None
    n_arm = len(arm_acts)

    print(f"[INFO] arm_acts={arm_acts}  gripper_act={gripper_act}")
    print(f"[INFO] ee_body={mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_id)}")
    print(f"[INFO] drawer_qpos_adr={drawer_qpos_adr}")

    # --- диапазоны гриппера ---
    g_low, g_high = model.actuator_ctrlrange[gripper_act]
    g_open  = g_low  + (g_high - g_low) * GRIPPER_OPEN_FRAC
    g_close = g_low  + (g_high - g_low) * GRIPPER_CLOSE_FRAC
    print(f"[INFO] gripper: open={g_open:.3f}, close={g_close:.3f}")

    # --- домашняя поза ---
    mujoco.mj_forward(model, data)
    home_ee     = data.xpos[ee_body_id].copy()
    home_qpos   = data.qpos[:n_arm].copy()
    home_grip_q = data.qpos[gripper_joint] if gripper_joint is not None else 0.0
    print(f"[INFO] home EE = {np.round(home_ee, 4)}")
    print(f"[INFO] home arm qpos = {np.round(home_qpos, 3)}")
    print(f"[INFO] home gripper qpos = {home_grip_q:.3f}")

    # --- цели: ручка закрытого и открытого ящика ---
    handle_closed = np.array([DRAWER_FRONT_X + HANDLE_OFFSET, 0.0, DRAWER_Z])
    handle_open   = handle_closed + np.array([DRAWER_RANGE, 0.0, 0.0])
    print(f"[INFO] handle closed = {np.round(handle_closed, 4)}")
    print(f"[INFO] handle open   = {np.round(handle_open, 4)}")

    # --- IK для grab и pull ---
    scratch = mujoco.MjData(model)
    grab_q, err_grab = ik_to_target(model, scratch, ee_body_id,
                                    handle_closed, home_qpos, n_arm,
                                    gripper_joint, g_close)
    pull_q, err_pull = ik_to_target(model, scratch, ee_body_id,
                                    handle_open, grab_q, n_arm,
                                    gripper_joint, g_close)
    print(f"[INFO] IK grab err = {err_grab*1000:.1f} mm, q = {np.round(grab_q, 3)}")
    print(f"[INFO] IK pull err = {err_pull*1000:.1f} mm, q = {np.round(pull_q, 3)}")

    # --- запуск ---
    with mujoco.viewer.launch_passive(model, data) as viewer:
        t0 = time.time()
        last_log = -1.0
        max_drawer = 0.0

        while viewer.is_running():
            t = time.time() - t0

            if t < T_REACH_START:
                arm_target, grip_val, phase = home_qpos, g_open, "init"
            elif t < T_REACH_END:
                a = (t - T_REACH_START) / (T_REACH_END - T_REACH_START)
                arm_target = home_qpos + a * (grab_q - home_qpos)
                grip_val, phase = g_open, "reach"
            elif t < T_GRASP_END:
                arm_target, grip_val, phase = grab_q, g_close, "grasp"
            elif t < T_PULL_END:
                a = (t - T_GRASP_END) / (T_PULL_END - T_GRASP_END)
                arm_target = grab_q + a * (pull_q - grab_q)
                grip_val, phase = g_close, "pull"
            elif t < T_RELEASE_END:
                arm_target, grip_val, phase = pull_q, g_open, "release"
            elif t < T_RETURN_END:
                a = (t - T_RELEASE_END) / (T_RETURN_END - T_RELEASE_END)
                arm_target = pull_q + a * (home_qpos - pull_q)
                grip_val, phase = g_open, "return"
            else:
                arm_target, grip_val, phase = home_qpos, g_open, "done"

            for j, act_id in enumerate(arm_acts):
                data.ctrl[act_id] = arm_target[j]
            data.ctrl[gripper_act] = grip_val

            mujoco.mj_step(model, data)
            viewer.sync()

            if drawer_qpos_adr is not None:
                dq = data.qpos[drawer_qpos_adr]
                if dq > max_drawer:
                    max_drawer = dq

            if t - last_log >= 0.5:
                ee_now = data.xpos[ee_body_id]
                dq = data.qpos[drawer_qpos_adr] if drawer_qpos_adr is not None else 0.0
                print(f"t={t:4.1f}s {phase:8s} drawer={dq:+.3f} "
                      f"ee=({ee_now[0]:+.3f},{ee_now[1]:+.3f},{ee_now[2]:+.3f})")
                last_log = t

            time.sleep(0.002)

        final_drawer = data.qpos[drawer_qpos_adr] if drawer_qpos_adr is not None else 0.0
        print(f"[DONE] max drawer = {max_drawer:.3f} m, final = {final_drawer:.3f} m")


if __name__ == "__main__":
    main()