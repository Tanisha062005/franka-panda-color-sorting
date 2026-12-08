import random
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from robot_descriptions import panda_mj_description


TABLE_TOP_Z = 0.30
TABLE_CENTER_X = 0.50
TABLE_HALF_X = 0.27
TABLE_HALF_Y = 0.56

BLOCK_HALF = 0.018
BLOCK_MASS = 0.10
GRASP_HOVER_Z = 0.28
READY_Q = np.array([0.0, -0.55, 0.0, -1.65, 0.0, 1.45, 0.78], dtype=np.float64)
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
ARM_ACTUATOR_NAMES = tuple(f"actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR_NAME = "actuator8"

COLOR_SPECS = {
    "red": {
        "count": 10,
        "rgba": [0.95, 0.20, 0.20, 1.0],
        "lane_y": -0.20,
        "box_bgr": (0, 0, 255),
    },
    "blue": {
        "count": 10,
        "rgba": [0.18, 0.45, 0.95, 1.0],
        "lane_y": 0.18,
        "box_bgr": (255, 120, 0),
    },
    "green": {
        "count": 5,
        "rgba": [0.18, 0.85, 0.35, 1.0],
        "lane_y": 0.36,
        "box_bgr": (0, 220, 0),
    },
}

SORT_ORDER = ("red", "blue", "green")
PHYSICS_STEPS_PER_FRAME = 10
CAMERA_FRAME_INTERVAL = 1.0 / 25.0
MAX_JOINT_SPEED = 2.2
MAX_JOINT_ACCEL = 10.0
WAYPOINT_TOLERANCE = 0.02
CLEARANCE_TOLERANCE = 0.025
MAX_STAGE_OVERRUN = 2.5
MAX_GRASP_CENTER_OFFSET = 0.07
CARTESIAN_GAIN = 4.5
POSTURE_GAIN = 0.7
IK_DAMPING = 0.045
BLOCK_GRASP_SOLREF = (0.005, 1.0)


def generate_scattered_positions(rng: random.Random):
    placed = [
        (
            0.32 + column * 0.058 + rng.uniform(-0.0015, 0.0015),
            -0.116 + row * 0.058 + rng.uniform(-0.0015, 0.0015),
        )
        for row in range(5)
        for column in range(5)
    ]
    rng.shuffle(placed)

    positions_by_color = {}
    cursor = 0
    for color in SORT_ORDER:
        count = COLOR_SPECS[color]["count"]
        positions_by_color[color] = placed[cursor : cursor + count]
        cursor += count
    return positions_by_color


def get_lane_slot_pos(color: str, slot_index: int):
    lane_y = COLOR_SPECS[color]["lane_y"]
    start_x = 0.285
    spacing_x = 0.0475
    x = start_x + slot_index * spacing_x
    z = TABLE_TOP_Z + BLOCK_HALF + 0.002
    return np.array([x, lane_y, z], dtype=np.float64)


def build_scene():
    scattered = generate_scattered_positions(random.Random(42))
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
        friction=[1.0, 0.02, 0.002],
        contype=1,
        conaffinity=1,
    )

    rail_h = 0.03
    rail_t = 0.015
    rail_z = TABLE_TOP_Z + rail_h / 2.0
    rail_rgba = [0.55, 0.40, 0.28, 0.2]
    rails = [
        ("rail_front", [TABLE_CENTER_X + TABLE_HALF_X, 0.0, rail_z], [rail_t, TABLE_HALF_Y, rail_h / 2.0]),
        ("rail_back", [TABLE_CENTER_X - TABLE_HALF_X, 0.0, rail_z], [rail_t, TABLE_HALF_Y, rail_h / 2.0]),
        ("rail_left", [TABLE_CENTER_X, -TABLE_HALF_Y, rail_z], [TABLE_HALF_X, rail_t, rail_h / 2.0]),
        ("rail_right", [TABLE_CENTER_X, TABLE_HALF_Y, rail_z], [TABLE_HALF_X, rail_t, rail_h / 2.0]),
    ]
    for name, pos, size in rails:
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=rail_rgba,
            contype=1,
            conaffinity=1,
        )

    for color in SORT_ORDER:
        lane_y = COLOR_SPECS[color]["lane_y"]
        red, green, blue, _ = COLOR_SPECS[color]["rgba"]
        spec.worldbody.add_geom(
            name=f"lane_guide_{color}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.525, lane_y, TABLE_TOP_Z + 0.001],
            size=[0.24, 0.026, 0.001],
            rgba=[red, green, blue, 0.35],
            contype=0,
            conaffinity=0,
        )

    block_entries = []
    for color in SORT_ORDER:
        for index, (block_x, block_y) in enumerate(scattered[color]):
            body_name = f"{color}_block_{index}"
            block = spec.worldbody.add_body(
                name=body_name,
                pos=[block_x, block_y, TABLE_TOP_Z + BLOCK_HALF + 0.001],
            )
            block.add_freejoint()
            block.add_geom(
                name=f"{body_name}_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[BLOCK_HALF, BLOCK_HALF, BLOCK_HALF],
                rgba=COLOR_SPECS[color]["rgba"],
                mass=BLOCK_MASS,
                friction=[1.0, 0.02, 0.002],
                contype=1,
                conaffinity=1,
            )
            spec.add_equality(
                name=f"grasp_{body_name}",
                type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                name1="hand",
                name2=body_name,
                active=0,
            )
            block_entries.append((color, index, body_name))

    spec.worldbody.add_camera(
        name="overhead_cam",
        pos=[TABLE_CENTER_X, 0.0, 1.45],
        quat=[1.0, 0.0, 0.0, 0.0],
    )
    return spec, block_entries


def detect_color_blobs_opencv(rgb_frame: np.ndarray, active_color: str):
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if active_color == "red":
        low_red = cv2.inRange(hsv, np.array([0, 110, 75]), np.array([12, 255, 255]))
        high_red = cv2.inRange(hsv, np.array([168, 110, 75]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(low_red, high_red)
    elif active_color == "blue":
        mask = cv2.inRange(hsv, np.array([95, 110, 75]), np.array([135, 255, 255]))
    else:
        mask = cv2.inRange(hsv, np.array([40, 90, 65]), np.array([88, 255, 255]))

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    box_color = COLOR_SPECS[active_color]["box_bgr"]

    for contour in contours:
        if cv2.contourArea(contour) < 12:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        center = (x + width // 2, y + height // 2)
        centers.append(center)
        cv2.rectangle(bgr, (x, y), (x + width, y + height), box_color, 2)
        cv2.circle(bgr, center, 3, (255, 255, 255), -1)

    cv2.putText(
        bgr,
        f"Physics Sort: {active_color.upper()} | Detected: {len(centers)}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    return centers, bgr


def named_id(model: mujoco.MjModel, object_type, name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Required MuJoCo object {name!r} was not found.")
    return object_id


def get_robot_indices(model: mujoco.MjModel):
    joint_ids = np.array(
        [named_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINT_NAMES],
        dtype=np.int32,
    )
    actuator_ids = np.array(
        [named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ARM_ACTUATOR_NAMES],
        dtype=np.int32,
    )
    for actuator_id, joint_id in zip(actuator_ids, joint_ids):
        if model.actuator_trnid[actuator_id, 0] != joint_id:
            raise RuntimeError("Panda arm actuator-to-joint mapping is not the expected one.")

    gripper_actuator_id = named_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME
    )
    return (
        joint_ids,
        model.jnt_qposadr[joint_ids].copy(),
        model.jnt_dofadr[joint_ids].copy(),
        actuator_ids,
        gripper_actuator_id,
    )


def set_gripper_ctrl(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_id: int,
    closed: bool,
):
    low, high = model.actuator_ctrlrange[actuator_id]
    data.ctrl[actuator_id] = low if closed else high


def compute_ik_joint_target(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_finger_id: int,
    right_finger_id: int,
    joint_ids: np.ndarray,
    qpos_addrs: np.ndarray,
    dof_addrs: np.ndarray,
    actuator_ids: np.ndarray,
    q_cmd: np.ndarray,
    qvel_cmd: np.ndarray,
    target_pos: np.ndarray,
    dt: float,
):
    safe_target = target_pos.copy()
    safe_target[2] = max(safe_target[2], TABLE_TOP_Z + BLOCK_HALF)
    grasp_center = 0.5 * (
        data.xpos[left_finger_id] + data.xpos[right_finger_id]
    )
    error = safe_target - grasp_center

    jacobian_left = np.zeros((3, model.nv), dtype=np.float64)
    jacobian_right = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacBody(model, data, jacobian_left, None, left_finger_id)
    mujoco.mj_jacBody(model, data, jacobian_right, None, right_finger_id)
    arm_jacobian = 0.5 * (
        jacobian_left[:, dof_addrs] + jacobian_right[:, dof_addrs]
    )

    damping = IK_DAMPING
    jjt = arm_jacobian @ arm_jacobian.T + damping**2 * np.eye(3)
    jacobian_pinv = arm_jacobian.T @ np.linalg.solve(jjt, np.eye(3))

    q_current = data.qpos[qpos_addrs]
    null_projector = np.eye(len(joint_ids)) - jacobian_pinv @ arm_jacobian
    desired_velocity = jacobian_pinv @ (CARTESIAN_GAIN * error)
    desired_velocity += null_projector @ (POSTURE_GAIN * (READY_Q - q_current))
    desired_velocity = np.clip(
        desired_velocity, -MAX_JOINT_SPEED, MAX_JOINT_SPEED
    )
    velocity_delta = np.clip(
        desired_velocity - qvel_cmd,
        -MAX_JOINT_ACCEL * dt,
        MAX_JOINT_ACCEL * dt,
    )
    qvel_cmd = np.clip(qvel_cmd + velocity_delta, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)
    q_cmd = q_cmd + qvel_cmd * dt

    for index, joint_id in enumerate(joint_ids):
        if model.jnt_limited[joint_id]:
            low, high = model.jnt_range[joint_id]
            q_cmd[index] = np.clip(q_cmd[index], low, high)
            if q_cmd[index] in (low, high):
                qvel_cmd[index] = 0.0

    data.ctrl[actuator_ids] = q_cmd
    return q_cmd, qvel_cmd


def attach_block(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_body_id: int,
    block_body_id: int,
    equality_id: int,
):
    hand_rotation = data.xmat[ee_body_id].reshape(3, 3)
    relative_position = hand_rotation.T @ (
        data.xpos[block_body_id] - data.xpos[ee_body_id]
    )
    inverse_hand_quat = np.empty(4, dtype=np.float64)
    relative_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_negQuat(inverse_hand_quat, data.xquat[ee_body_id])
    mujoco.mju_mulQuat(relative_quat, inverse_hand_quat, data.xquat[block_body_id])

    model.eq_data[equality_id, 0:3] = 0.0
    model.eq_data[equality_id, 3:6] = relative_position
    model.eq_data[equality_id, 6:10] = relative_quat
    data.eq_active[equality_id] = 1
    mujoco.mj_forward(model, data)


def has_gripper_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    block_body_id: int,
    gripper_body_ids: tuple[int, ...],
) -> bool:
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        body1 = model.geom_bodyid[contact.geom1]
        body2 = model.geom_bodyid[contact.geom2]
        if (
            body1 == block_body_id
            and body2 in gripper_body_ids
            or body2 == block_body_id
            and body1 in gripper_body_ids
        ):
            return True
    return False


def smoothstep(progress: float) -> float:
    progress = float(np.clip(progress, 0.0, 1.0))
    return progress * progress * (3.0 - 2.0 * progress)


def make_block_plan(
    block_pos: np.ndarray,
    slot_pos: np.ndarray,
):
    hover = np.array([0.0, 0.0, GRASP_HOVER_Z], dtype=np.float64)
    return [
        ("APPROACH", block_pos + hover, 0.35),
        ("LOWER", block_pos, 0.25),
        ("ATTACH", block_pos, 0.42),
        ("LIFT", block_pos + hover, 0.30),
        ("TRANSIT", slot_pos + hover, 0.45),
        ("PLACE", slot_pos, 0.50),
        ("RELEASE", slot_pos, 0.32),
        ("RETREAT", slot_pos + hover, 0.30),
    ]


def main():
    spec, block_entries = build_scene()
    model = spec.compile()
    data = mujoco.MjData(model)

    joint_ids, qpos_addrs, dof_addrs, actuator_ids, gripper_actuator_id = (
        get_robot_indices(model)
    )
    for index, qpos_addr in enumerate(qpos_addrs):
        data.qpos[qpos_addr] = READY_Q[index]
    for finger_name in ("finger_joint1", "finger_joint2"):
        finger_joint_id = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, finger_name)
        data.qpos[model.jnt_qposadr[finger_joint_id]] = 0.04

    mujoco.mj_forward(model, data)
    ee_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    left_finger_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
    right_finger_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
    block_info = {}
    for color, index, body_name in block_entries:
        body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        equality_id = named_id(
            model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{body_name}"
        )
        model.eq_solref[equality_id] = BLOCK_GRASP_SOLREF
        joint_id = model.body_jntadr[body_id]
        if (
            model.body_jntnum[body_id] != 1
            or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE
        ):
            raise RuntimeError(f"Block {body_name} must have exactly one free joint.")
        block_info[body_name] = {
            "body_id": body_id,
            "equality_id": equality_id,
            "dof_address": model.jnt_dofadr[joint_id],
        }

    finger_midpoint = 0.5 * (
        data.xpos[left_finger_id] + data.xpos[right_finger_id]
    )
    q_cmd = data.qpos[qpos_addrs].copy()
    qvel_cmd = np.zeros(len(joint_ids), dtype=np.float64)
    data.ctrl[actuator_ids] = q_cmd
    set_gripper_ctrl(model, data, gripper_actuator_id, closed=False)

    camera_id = named_id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    renderer = mujoco.Renderer(model, height=240, width=320)
    gripper_body_ids = (ee_body_id, left_finger_id, right_finger_id)
    lane_counters = {color: 0 for color in SORT_ORDER}
    queue_index = 0
    plan = None
    current_slot_pos = None
    segment_index = 0
    segment_elapsed = 0.0
    segment_start = finger_midpoint.copy()
    holding_body_name = None
    holding_block_offset = None
    holding_block_quat = None
    announced_colors = set()
    camera_elapsed = 0.0
    start_wall_time = time.perf_counter()
    dt = model.opt.timestep

    print("Starting physics sort: 10 RED -> 10 BLUE -> 5 GREEN")
    print("Physics runs without extra sleep throttling.")

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [TABLE_CENTER_X, 0.0, 0.36]
            viewer.cam.distance = 1.85
            viewer.cam.elevation = -32
            viewer.cam.azimuth = 135

            running = True
            while running and viewer.is_running():
                for _ in range(PHYSICS_STEPS_PER_FRAME):
                    if queue_index < len(block_entries):
                        color, _, body_name = block_entries[queue_index]
                        if color not in announced_colors:
                            print(f"--- Sorting {color.upper()} blocks ---")
                            announced_colors.add(color)

                        if plan is None:
                            info = block_info[body_name]
                            block_pos = data.xpos[info["body_id"]].copy()
                            slot_pos = get_lane_slot_pos(
                                color, lane_counters[color]
                            )
                            current_slot_pos = slot_pos
                            plan = make_block_plan(
                                block_pos, slot_pos
                            )
                            segment_index = 0
                            segment_elapsed = 0.0
                            segment_start = 0.5 * (
                                data.xpos[left_finger_id] + data.xpos[right_finger_id]
                            )

                        stage, segment_target, segment_duration = plan[segment_index]

                        if stage == "PLACE" and holding_body_name:
                            if current_slot_pos is None:
                                raise RuntimeError(
                                    "The active block has no destination lane slot."
                                )
                            held_info = block_info[holding_body_name]
                            finger_midpoint = 0.5 * (
                                data.xpos[left_finger_id]
                                + data.xpos[right_finger_id]
                            )
                            segment_target = finger_midpoint + (
                                current_slot_pos - data.xpos[held_info["body_id"]]
                            )
                        elif stage == "RELEASE" and holding_body_name:
                            segment_target = segment_start.copy()
                        elif stage == "RETREAT":
                            segment_target = segment_start.copy()
                            segment_target[2] += GRASP_HOVER_Z
                        if stage in ("ATTACH", "LIFT", "TRANSIT", "PLACE"):
                            set_gripper_ctrl(
                                model, data, gripper_actuator_id, closed=True
                            )
                        else:
                            set_gripper_ctrl(
                                model, data, gripper_actuator_id, closed=False
                            )

                        if holding_body_name is not None:
                            if (
                                holding_block_offset is None
                                or holding_block_quat is None
                            ):
                                raise RuntimeError(
                                    "The attached block pose was not initialized."
                                )
                            equality_id = block_info[holding_body_name][
                                "equality_id"
                            ]
                            hand_rotation = data.xmat[ee_body_id].reshape(3, 3)
                            model.eq_data[equality_id, 3:6] = (
                                hand_rotation.T @ holding_block_offset
                            )
                            inverse_hand_quat = np.empty(4, dtype=np.float64)
                            relative_block_quat = np.empty(4, dtype=np.float64)
                            mujoco.mju_negQuat(
                                inverse_hand_quat, data.xquat[ee_body_id]
                            )
                            mujoco.mju_mulQuat(
                                relative_block_quat,
                                inverse_hand_quat,
                                holding_block_quat,
                            )
                            model.eq_data[equality_id, 6:10] = relative_block_quat

                        progress = smoothstep(segment_elapsed / segment_duration)
                        target = segment_start + progress * (
                            segment_target - segment_start
                        )
                        q_cmd, qvel_cmd = compute_ik_joint_target(
                            model,
                            data,
                            left_finger_id,
                            right_finger_id,
                            joint_ids,
                            qpos_addrs,
                            dof_addrs,
                            actuator_ids,
                            q_cmd,
                            qvel_cmd,
                            target,
                            dt,
                        )
                        mujoco.mj_step(model, data)
                        segment_elapsed += dt

                        position_error = float(
                            np.linalg.norm(
                                segment_target
                                - 0.5
                                * (
                                    data.xpos[left_finger_id]
                                    + data.xpos[right_finger_id]
                                )
                            )
                        )
                        ready_to_advance = segment_elapsed >= segment_duration
                        if stage in ("APPROACH", "LIFT", "TRANSIT", "RETREAT"):
                            ready_to_advance = (
                                ready_to_advance
                                and position_error < CLEARANCE_TOLERANCE
                            )

                        if ready_to_advance and stage == "ATTACH":
                            info = block_info[body_name]
                            finger_midpoint = 0.5 * (
                                data.xpos[left_finger_id] + data.xpos[right_finger_id]
                            )
                            grasp_error = float(
                                np.linalg.norm(
                                    finger_midpoint - data.xpos[info["body_id"]]
                                )
                            )
                            has_contact = has_gripper_contact(
                                model,
                                data,
                                info["body_id"],
                                gripper_body_ids,
                            )
                            if has_contact and grasp_error <= MAX_GRASP_CENTER_OFFSET:
                                holding_block_offset = (
                                    data.xpos[info["body_id"]] - data.xpos[ee_body_id]
                                )
                                holding_block_quat = data.xquat[
                                    info["body_id"]
                                ].copy()
                                attach_block(
                                    model,
                                    data,
                                    ee_body_id,
                                    info["body_id"],
                                    info["equality_id"],
                                )
                                holding_body_name = body_name
                                print(
                                    f"Attached {body_name} after the "
                                    "lower-and-close phase."
                                )
                            else:
                                ready_to_advance = False

                        if ready_to_advance and stage == "PLACE":
                            ready_to_advance = (
                                position_error < WAYPOINT_TOLERANCE
                            )

                        if ready_to_advance and stage == "RELEASE":
                            if holding_body_name is None:
                                raise RuntimeError(
                                    f"Cannot release {body_name}: no block is attached."
                                )
                            equality_id = block_info[holding_body_name]["equality_id"]
                            if data.eq_active[equality_id]:
                                data.eq_active[equality_id] = 0
                                dof_address = block_info[holding_body_name]["dof_address"]
                                data.qvel[dof_address : dof_address + 6] = 0.0
                                mujoco.mj_forward(model, data)
                            holding_body_name = None
                            holding_block_offset = None
                            holding_block_quat = None

                        if ready_to_advance and stage == "RETREAT":
                            lane_counters[color] += 1
                            queue_index += 1
                            plan = None
                            if queue_index == len(block_entries):
                                elapsed_sim = data.time
                                elapsed_wall = time.perf_counter() - start_wall_time
                                print(
                                    f"Done! Sorted {queue_index} blocks in "
                                    f"{elapsed_sim:.1f}s simulated "
                                    f"({elapsed_wall:.1f}s wall time)."
                                )
                        elif ready_to_advance:
                            segment_index += 1
                            segment_elapsed = 0.0
                            segment_start = 0.5 * (
                                data.xpos[left_finger_id] + data.xpos[right_finger_id]
                            )

                        if segment_elapsed > segment_duration + MAX_STAGE_OVERRUN:
                            raise RuntimeError(
                                f"End effector did not reach the {stage.lower()} "
                                f"waypoint for {body_name}; remaining error is "
                                f"{position_error:.3f} m."
                            )
                    else:
                        set_gripper_ctrl(
                            model, data, gripper_actuator_id, closed=False
                        )
                        data.ctrl[actuator_ids] = q_cmd
                        mujoco.mj_step(model, data)

                    camera_elapsed += dt

                viewer.sync()
                if camera_elapsed >= CAMERA_FRAME_INTERVAL:
                    active_color = (
                        block_entries[queue_index][0]
                        if queue_index < len(block_entries)
                        else SORT_ORDER[-1]
                    )
                    renderer.update_scene(data, camera=camera_id)
                    rgb_frame = renderer.render()
                    _, annotated_bgr = detect_color_blobs_opencv(
                        rgb_frame, active_color
                    )
                    cv2.imshow("Physics Color Sorter (OpenCV)", annotated_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        running = False
                    camera_elapsed %= CAMERA_FRAME_INTERVAL

    finally:
        renderer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
