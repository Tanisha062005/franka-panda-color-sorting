import time
import cv2
import mujoco
import mujoco.viewer
import numpy as np
from robot_descriptions import panda_mj_description


def build_scene():
    spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)

    # Lighting & floor
    spec.worldbody.add_light(
        pos=[0.5, 0.0, 3.0],
        dir=[-0.2, 0.0, -1.0],
        diffuse=[0.95, 0.92, 0.88],
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4.0, 4.0, 0.1],
        rgba=[0.88, 0.89, 0.92, 1.0],
    )

    # Work table in front of Panda (Panda sits around x=0, y=0)
    table_x, table_y = 0.55, 0.0
    table_top_z = 0.30
    spec.worldbody.add_geom(
        name="work_table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[table_x, table_y, table_top_z / 2.0],
        size=[0.35, 0.45, table_top_z / 2.0],
        rgba=[0.65, 0.48, 0.35, 1.0],
    )

    # Red target block on the table
    spec.worldbody.add_geom(
        name="red_block",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.52, -0.12, table_top_z + 0.03],
        size=[0.03, 0.03, 0.03],
        rgba=[0.95, 0.20, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Blue block on the table
    spec.worldbody.add_geom(
        name="blue_block",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.58, 0.14, table_top_z + 0.03],
        size=[0.03, 0.03, 0.03],
        rgba=[0.20, 0.45, 0.95, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Overhead camera looking straight down (-Z) at the work table via 180 deg X-rotation quat
    spec.worldbody.add_camera(
        name="overhead_cam",
        pos=[0.55, 0.0, 1.25],
        quat=[0.0, 1.0, 0.0, 0.0],
    )

    return spec


def detect_red_block_opencv(rgb_frame: np.ndarray):
    """Return (cx, cy) pixel center of the largest red region, or None."""
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, np.array([0, 110, 80]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([168, 110, 80]), np.array([179, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, bgr

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25:
        return None, bgr

    moments = cv2.moments(largest)
    if moments["m00"] == 0:
        return None, bgr

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    cv2.circle(bgr, (cx, cy), 8, (0, 255, 0), 2)
    cv2.putText(
        bgr, f"RED ({cx},{cy})", (cx + 10, cy - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
    )
    return (cx, cy), bgr


def main():
    spec = build_scene()
    model = spec.compile()
    data = mujoco.MjData(model)

    print(f"Panda loaded | Joints: {model.njnt} | Actuators: {model.nu}")
    for i in range(model.nu):
        print(f"  Actuator {i}: {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)}")

    cam_w, cam_h = 320, 240
    renderer = mujoco.Renderer(model, height=cam_h, width=cam_w)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")

    step_counter = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.45, 0.0, 0.35]
        viewer.cam.distance = 1.5
        viewer.cam.elevation = -25
        viewer.cam.azimuth = 140

        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()

            if step_counter % 10 == 0:
                renderer.update_scene(data, camera=cam_id)
                rgb = renderer.render()
                center, annotated_bgr = detect_red_block_opencv(rgb)

                if center is not None:
                    cx, cy = center
                    if model.nu >= 2:
                        norm_y = (cx - cam_w / 2.0) / (cam_w / 2.0)
                        norm_x = (cy - cam_h / 2.0) / (cam_h / 2.0)
                        data.ctrl[0] = np.clip(-norm_y * 0.8, -1.5, 1.5)
                        data.ctrl[1] = np.clip(0.35 + norm_x * 0.4, -1.0, 1.2)

                cv2.imshow("Overhead Camera (OpenCV)", annotated_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            step_counter += 1
            elapsed = time.time() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)

    renderer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()