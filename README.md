# Franka Panda Vision-Guided Color Sorting (MuJoCo)

A physics-based robotic manipulation simulation in **MuJoCo** using a pre-built **Franka Panda** arm and **OpenCV** to detect, pick, and sort 25 scattered multi-color blocks (10 red, 10 blue, 5 green) into aligned straight rows on a table.

## Key Features
- **Color-Based Perception:** Detects and classifies red, blue, and green blocks using OpenCV vision processing.
- **Physics-Based Pick & Place:** Executes grasp, lift, transport, and placement routines inside MuJoCo with collision-aware row alignment so newly placed blocks do not disturb previously sorted ones.
- **Modular Python Pipeline:** Built in Python using `mujoco`, `numpy`, `opencv-python`, and `robot_descriptions`.

## Tech Stack
- Python
- MuJoCo
- OpenCV
- NumPy
- Franka Panda (`robot_descriptions`)

## How to Run
```bash
pip install mujoco opencv-python numpy robot_descriptions
python physics_sort_blocks.py