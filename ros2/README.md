# ROS 2 workspace

ROS 2 **Lyrical** colcon workspace for the rocker-bogie rover, with **Gazebo** (gz-sim 10) simulation.

## Packages

| Package | Used by | Contents |
|---|---|---|
| `rover_description` | sim + real robot | Robot model (URDF/xacro, meshes), `robot_state_publisher` launch, RViz viewer |
| `rover_gazebo` | sim only | Gazebo world, Gazebo plugins (drive, joint states), ROS↔Gazebo bridge, sim launch |

```
src/
├── rover_description/
│   ├── urdf/rover.urdf.xacro       generated robot model (do not edit by hand)
│   ├── urdf/fix_solidworks_urdf.py generates the above from the SolidWorks export
│   ├── urdf/original/              raw SolidWorks export, untouched
│   ├── meshes/                     STL meshes
│   ├── launch/rsp.launch.py        robot_state_publisher (args: model, use_sim_time)
│   ├── launch/display.launch.py    model in RViz, no simulator
│   └── rviz/display.rviz
└── rover_gazebo/
    ├── urdf/rover_sim.urdf.xacro   robot model + Gazebo extras
    ├── urdf/rover.gazebo.xacro     DiffDrive, JointStatePublisher, wheel friction
    ├── worlds/empty.sdf            scene: ground, light, physics (bullet-featherstone)
    ├── config/bridge.yaml          topics bridged between ROS and Gazebo
    └── launch/gazebo.launch.py
```

## Build

```bash
cd ros2
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
```

With `--symlink-install`, edits to existing launch/URDF/world/config files apply on the next launch.
Rebuild only after adding files or packages.

On the real robot, skip the simulator packages:

```bash
colcon build --symlink-install --packages-up-to rover_description   # or rover_bringup, once it exists
```

## Run

**Simulation**

```bash
ros2 launch rover_gazebo gazebo.launch.py
```

| Argument | Default | |
|---|---|---|
| `gui` | `true` | `false` runs Gazebo headless |
| `rviz` | `false` | also open RViz (set fixed frame to `odom`) |
| `world` | `worlds/empty.sdf` | path to another SDF world |

Drive it from another terminal (Ctrl+C to stop):

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"
```

**View the model only**

```bash
ros2 launch rover_description display.launch.py            # joint sliders; needs ros-lyrical-joint-state-publisher-gui
ros2 launch rover_description display.launch.py gui:=false # no sliders; moving joints show as missing TF
```

## Topics

| Topic | Type | Direction |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | in — drive command |
| `/odom` | `nav_msgs/Odometry` | out — wheel odometry |
| `/tf` | `tf2_msgs/TFMessage` | out — `odom → base_footprint` (sim) and link frames |
| `/joint_states` | `sensor_msgs/JointState` | out — rocker, bogie and wheel joints |
| `/robot_description` | `std_msgs/String` | out — URDF |
| `/clock` | `rosgraph_msgs/Clock` | out — sim time (sim only) |

The real robot's drivers should use the same topic names, so code written against the sim runs unchanged.

Frames: `base_footprint` (root) → `base_link` → rockers → bogies → wheels; `LiDAR` and `camera` are fixed to `base_link`.

## Updating the robot model

After re-exporting from SolidWorks, replace `urdf/original/rover_solidworks_export.urdf` and the `meshes/`, then regenerate:

```bash
cd src/rover_description
python3 urdf/fix_solidworks_urdf.py urdf/original/rover_solidworks_export.urdf urdf/rover.urdf.xacro
```

The script fixes the problems in the raw export (invalid package name in mesh paths, joint/link name
clashes, zero joint limits, a misplaced `br_wheel` frame, reversed left-wheel axes, no rocker
differential, mesh collisions). Its docstring lists every change.

## Known issues

- Turning in place collapses the chassis: rocker and bogie joints slam to their limits (body ends up ~60° pitched).
- Driving straight drifts sideways (~16° over 1.7 m), probably from left/right CAD asymmetry or wheel friction.
- The rocker differential is a mimic joint, which needs the bullet-featherstone physics engine (set in `worlds/empty.sdf`); DART ignores it.
- LiDAR and camera are geometry only: no simulated sensors yet.

## Troubleshooting

- **"Another world of the same name is running"**: an earlier Gazebo server is still alive. Close it, then relaunch.
- **Meshes missing in Gazebo**: launch through `gazebo.launch.py`, which adds `rover_description`'s install path to `GZ_SIM_RESOURCE_PATH`.
