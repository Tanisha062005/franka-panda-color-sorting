import random
import time
import cv2
import mujoco
import mujoco.viewer
import numpy as np
from robot_descriptions import panda_mj_description

TABLE_TOP_Z = 0.30
TABLE_CENTER_X = 0.66
TABLE_HALF_X = 0.34   # X: [0.32, 1.00]
TABLE_HALF_Y = 0.50   # Y: [-0.50, 0.50]

BLOCK_HALF = 0.016
READY_Q = np.array([0.0, -0.55, 0.0, -1.65, 0.0, 1.45, 0.78], dtype=np.float64)

COLOR_SPECS = {
    "red": {
        "count": 10,
        "rgba": [0.95, 0.20, 0.20, 1.0],
        "lane_y": -0.25,
        "box_bgr": (0, 0, 255),
    },
    "blue": {
        "count": 10,
        "rgba": [0.18, 0.45, 0.95, 1.0],
        "lane_y": 0.00,
        "box_bgr": (255, 120, 0),
    },
    "green": {
        "count": 5,
        "rgba": [0.18, 0.85, 0.35, 1.0],
        "lane_y": 0.25,
        "box_bgr": (0, 220, 0),
    },
}

SORT_ORDER = ["red", "blue", "green"]


def generate_scattered_positions(rng: random.Random):
    placed = []
    min_dist = BLOCK_HALF * 2.8
    total_needed = sum(COLOR_SPECS[c]["count"] for c in SORT_ORDER)

    for _ in range(total_needed):
        for _ in range(600):
            x = rng.uniform(0.42, 0.55)
            y = rng.uniform(-0.36, 0.36)
            if all(np.hypot(x - px, y - py) >= min_dist for px, py in placed):
                placed.append((x, y))
                break
        else:
            idx = len(placed)
            x = 0.42 + (idx % 4) * 0.042
            y = -0.34 + (idx // 4) * 0.11
            placed.append((x, y))

    positions_by_color = {}
    cursor = 0
    for color in SORT_ORDER:
        c = COLOR_SPECS[color]["count"]
        positions_by_color[color] = placed[cursor : cursor + c]
        cursor += c
    return positions_by_color


def get_lane_slot_pos(color: str, slot_index: int):
    lane_y = COLOR_SPECS[color]["lane_y"]
    start_x = 0.62
    spacing_x = BLOCK_HALF * 2.35
    x = start_x + slot_index * spacing_x
    z = TABLE_TOP_Z + BLOCK_HALF
    return np.array([x, lane_y, z], dtype=np.float64)


def build_scene():
    rng = random.Random(42)
    scattered = generate_scattered_positions(rng)

    spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)

    spec.worldbody.add_light(
        pos=[0.65, 0.0, 3.0],
        dir=[-0.15, 0.0, -1.0],
        diffuse=[0.95, 0.92, 0.88],
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4.0, 4.0, 0.1],
        rgba=[0.88, 0.89, 0.92, 1.0],
    )

    spec.worldbody.add_geom(
        name="work_table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[TABLE_CENTER_X, 0.0, TABLE_TOP_Z / 2.0],
        size=[TABLE_HALF_X, TABLE_HALF_Y, TABLE_TOP_Z / 2.0],
        rgba=[0.65, 0.48, 0.35, 1.0],
    )

    for color in SORT_ORDER:
        lane_y = COLOR_SPECS[color]["lane_y"]
        r, g, b, _ = COLOR_SPECS[color]["rgba"]
        spec.worldbody.add_geom(
            name=f"lane_guide_{color}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.78, lane_y, TABLE_TOP_Z + 0.001],
            size=[0.18, 0.022, 0.001],
            rgba=[r, g, b, 0.35],
            contype=0,
            conaffinity=0,
        )

    block_entries = []
    for color in SORT_ORDER:
        rgba = COLOR_SPECS[color]["rgba"]
        for idx, (bx, by) in enumerate(scattered[color]):
            name = f"{color}_block_{idx}"
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[bx, by, TABLE_TOP_Z + BLOCK_HALF],
                size=[BLOCK_HALF, BLOCK_HALF, BLOCK_HALF],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )
            block_entries.append((color, idx, name))

    spec.worldbody.add_camera(
        name="overhead_cam",
        pos=[0.65, 0.0, 1.38],
        quat=[0.0, 1.0, 0.0, 0.0],
    )

    return spec, block_entries


def detect_color_blobs_opencv(rgb_frame: np.ndarray, active_color: str):
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if active_color == "red":
        m1 = cv2.inRange(hsv, np.array([0, 110, 75]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([168, 110, 75]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif active_color == "blue":
        mask = cv2.inRange(hsv, np.array([95, 110, 75]), np.array([135, 255, 255]))
    else:
        mask = cv2.inRange(hsv, np.array([40, 90, 65]), np.array([88, 255, 255]))

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    box_color = COLOR_SPECS[active_color]["box_bgr"]

    for cnt in contours:
        if cv2.contourArea(cnt) < 10:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        centers.append((cx, cy))
        cv2.rectangle(bgr, (x, y), (x + w, y + h), box_color, 2)
        cv2.circle(bgr, (cx, cy), 3, (255, 255, 255), -1)

    cv2.putText(
        bgr,
        f"Sorting: {active_color.upper()} | Detected: {len(centers)}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    return centers, bgr


def find_ee_body_id(model: mujoco.MjModel) -> int:
    for candidate in ("hand", "left_finger", "right_finger", "link7"):
        for b in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if candidate in bname.lower():
                return b
    return max(1, model.nbody - 1)


def set_gripper_state(model: mujoco.MjModel, data: mujoco.MjData, closed: bool):
    target_val = 0.012 if closed else 0.04
    for i in range(7, model.nu):
        aname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
        if "finger" in aname or "gripper" in aname:
            data.ctrl[i] = target_val
    for j in range(model.njnt):
        jname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
        if "finger" in jname:
            qadr = model.jnt_qposadr[j]
            if qadr < model.nq:
                data.qpos[qadr] = target_val


def step_ik_posture_safe(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_body_id: int,
    target_pos: np.ndarray,
    min_ee_z: float,
):
    """Damped IK with null-space pull toward READY_Q so the arm stays upright above the table."""
    safe_target = target_pos.copy()
    safe_target[2] = max(safe_target[2], min_ee_z)

    mujoco.mj_forward(model, data)
    current_pos = data.xpos[ee_body_id].copy()
    err = safe_target - current_pos
    dist = float(np.linalg.norm(err))

    if dist < 0.014:
        return dist

    step_len = min(0.022, dist * 0.35)
    step_err = (err / dist) * step_len

    n_arm_q = min(7, model.nq)
    jacp_full = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacBody(model, data, jacp_full, None, ee_body_id)
    J = jacp_full[:, :n_arm_q]

    lam = 0.08
    jjt = J @ J.T + (lam ** 2) * np.eye(3)
    J_pinv = J.T @ np.linalg.solve(jjt, np.eye(3))

    q_curr = data.qpos[:n_arm_q].copy()
    q_ref = READY_Q[:n_arm_q]
    q_posture = 0.06 * (q_ref - q_curr)

    # Null-space projection keeps arm posture natural without fighting end-effector tracking
    null_proj = np.eye(n_arm_q) - J_pinv @ J
    dq_arm = J_pinv @ step_err + null_proj @ q_posture
    dq_arm = np.clip(dq_arm, -0.05, 0.05)

    q_prev = q_curr.copy()
    q_next = q_curr + dq_arm

    for j in range(model.njnt):
        qpos_adr = model.jnt_qposadr[j]
        if qpos_adr < n_arm_q and model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            q_next[qpos_adr] = np.clip(q_next[qpos_adr], lo, hi)

    data.qpos[:n_arm_q] = q_next
    data.qvel[:n_arm_q] = 0.0
    mujoco.mj_forward(model, data)

    if data.xpos[ee_body_id][2] < min_ee_z:
        data.qpos[:n_arm_q] = q_prev
        mujoco.mj_forward(model, data)

    if model.nu > 0:
        limit = min(model.nu, n_arm_q)
        data.ctrl[:limit] = data.qpos[:limit]

    return float(np.linalg.norm(safe_target - data.xpos[ee_body_id]))


def main():
    spec, block_entries = build_scene()
    model = spec.compile()
    data = mujoco.MjData(model)

    for i, val in enumerate(READY_Q[: min(7, model.nq)]):
        data.qpos[i] = val
    mujoco.mj_forward(model, data)

    ee_body_id = find_ee_body_id(model)

    block_geom_ids = {}
    block_positions = {}
    for color, idx, name in block_entries:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        block_geom_ids[name] = gid
        block_positions[name] = model.geom_pos[gid].copy()

    queue = [(color, idx, name) for color, idx, name in block_entries]
    q_idx = 0

    phase = "HOVER_PICK"
    phase_steps = 0
    holding_block = False
    lane_counters = {"red": 0, "blue": 0, "green": 0}
    total_sorted = 0
    announced_colors = set()

    cam_w, cam_h = 320, 240
    renderer = mujoco.Renderer(model, height=cam_h, width=cam_w)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")

    start_time = time.time()
    print("Starting ~45-50s sort: 10 RED -> 10 BLUE -> 5 GREEN")

    step_counter = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.62, 0.0, 0.36]
        viewer.cam.distance = 1.85
        viewer.cam.elevation = -32
        viewer.cam.azimuth = 135

        while viewer.is_running():
            if q_idx < len(queue):
                color, _idx, name = queue[q_idx]
                if color not in announced_colors:
                    print(f"--- Sorting {color.upper()} blocks ---")
                    announced_colors.add(color)

                blk_pos = block_positions[name].copy()
                slot_pos = get_lane_slot_pos(color, lane_counters[color])

                hover_z = TABLE_TOP_Z + 0.13
                pick_ee_z = TABLE_TOP_Z + BLOCK_HALF + 0.046
                place_ee_z = TABLE_TOP_Z + BLOCK_HALF + 0.046

                advanced = False
                if phase == "HOVER_PICK":
                    holding_block = False
                    set_gripper_state(model, data, closed=False)
                    target = np.array([blk_pos[0], blk_pos[1], hover_z])
                    if step_ik_posture_safe(model, data, ee_body_id, target, pick_ee_z) < 0.022:
                        phase = "LOWER_PICK"
                        advanced = True

                elif phase == "LOWER_PICK":
                    set_gripper_state(model, data, closed=False)
                    target = np.array([blk_pos[0], blk_pos[1], pick_ee_z])
                    if step_ik_posture_safe(model, data, ee_body_id, target, pick_ee_z) < 0.020:
                        set_gripper_state(model, data, closed=True)
                        holding_block = True
                        phase = "LIFT_CARRY"
                        advanced = True

                elif phase == "LIFT_CARRY":
                    set_gripper_state(model, data, closed=True)
                    mid_xy = 0.5 * (blk_pos[:2] + slot_pos[:2])
                    target = np.array([mid_xy[0], mid_xy[1], hover_z])
                    dist = step_ik_posture_safe(model, data, ee_body_id, target, pick_ee_z)

                    if holding_block:
                        carried_pos = data.xpos[ee_body_id] - np.array([0.0, 0.0, 0.028])
                        carried_pos[2] = max(carried_pos[2], TABLE_TOP_Z + BLOCK_HALF)
                        block_positions[name] = carried_pos
                        model.geom_pos[block_geom_ids[name]] = carried_pos

                    if dist < 0.024:
                        phase = "PLACE_LINE"
                        advanced = True

                elif phase == "PLACE_LINE":
                    set_gripper_state(model, data, closed=True)
                    target = np.array([slot_pos[0], slot_pos[1], place_ee_z])
                    dist = step_ik_posture_safe(model, data, ee_body_id, target, pick_ee_z)

                    if holding_block:
                        carried_pos = data.xpos[ee_body_id] - np.array([0.0, 0.0, 0.028])
                        carried_pos[2] = max(carried_pos[2], TABLE_TOP_Z + BLOCK_HALF)
                        block_positions[name] = carried_pos
                        model.geom_pos[block_geom_ids[name]] = carried_pos

                    if dist < 0.020:
                        set_gripper_state(model, data, closed=False)
                        holding_block = False
                        block_positions[name] = slot_pos.copy()
                        model.geom_pos[block_geom_ids[name]] = slot_pos.copy()
                        lane_counters[color] += 1
                        total_sorted += 1
                        q_idx += 1
                        phase = "HOVER_PICK"
                        advanced = True
                        if q_idx == len(queue):
                            elapsed_sec = time.time() - start_time
                            print(f"Done! Sorted all {total_sorted} blocks in {elapsed_sec:.1f}s.")

                if advanced:
                    phase_steps = 0
                else:
                    phase_steps += 1
                    if phase_steps > 55:
                        phase_steps = 0
                        if phase == "HOVER_PICK":
                            phase = "LOWER_PICK"
                        elif phase == "LOWER_PICK":
                            set_gripper_state(model, data, closed=True)
                            holding_block = True
                            phase = "LIFT_CARRY"
                        elif phase == "LIFT_CARRY":
                            phase = "PLACE_LINE"
                        elif phase == "PLACE_LINE":
                            set_gripper_state(model, data, closed=False)
                            holding_block = False
                            block_positions[name] = slot_pos.copy()
                            model.geom_pos[block_geom_ids[name]] = slot_pos.copy()
                            lane_counters[color] += 1
                            total_sorted += 1
                            q_idx += 1
                            phase = "HOVER_PICK"
                            if q_idx == len(queue):
                                elapsed_sec = time.time() - start_time
                                print(f"Done! Sorted all {total_sorted} blocks in {elapsed_sec:.1f}s.")
            else:
                holding_block = False
                set_gripper_state(model, data, closed=False)
                target = np.array([0.52, 0.0, TABLE_TOP_Z + 0.24])
                step_ik_posture_safe(model, data, ee_body_id, target, TABLE_TOP_Z + 0.05)

            mujoco.mj_forward(model, data)
            viewer.sync()

            if step_counter % 15 == 0:
                active_color = queue[q_idx][0] if q_idx < len(queue) else "green"
                renderer.update_scene(data, camera=cam_id)
                rgb = renderer.render()
                _, annotated_bgr = detect_color_blobs_opencv(rgb, active_color)
                cv2.imshow("Color Sorter Vision (OpenCV)", annotated_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            step_counter += 1
            time.sleep(0.002)

    renderer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()