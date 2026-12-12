import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class RobotConfig:
    chassis_size: tuple = (0.30, 0.18, 0.06)  # metres (length, width, height)
    chassis_mass: float = 2.4  # kg
    wheel_radius: float = 0.06
    wheel_width: float = 0.03
    wheel_mass: float = 0.1
    track_width: float = 0.23  # metres between the wheels
    caster_radius: float = 0.025
    caster_mass: float = 0.05
    ground_clearance: float = 0.06
    wheel_friction: tuple = (1.0, 0.005, 0.0001)
    chassis_friction: tuple = (1.0, 0.005, 0.0001)
    caster_friction: tuple = (0.0, 0.0, 0.0)  # slides freely
    max_wheel_speed: float = 6.0  # rad/s
    velocity_gain: float = 0.05
    torque_limit: float = 0.2  # Nm
    camera_fov: float = math.radians(81.3)  # diagonal fov of the sony imx214
    camera_pixels: tuple = (4208, 3120)
    camera_mount: tuple = (0.15, 0.0, 0.03)  # Placeholder
    camera_tilt: float = 0.0  # Placeholder

    @property
    def camera_tangents(self):
        """tan of half the horizontal and vertical fov"""
        width, height = self.camera_pixels
        # Horizontal and vertical fov from the diagonal
        per_pixel = math.tan(self.camera_fov / 2) / math.hypot(width, height)
        return per_pixel * width, per_pixel * height

    @property
    def body_height(self):
        return self.ground_clearance + self.chassis_size[2] / 2


def add_robot(spec, config):
    body = spec.worldbody.add_body(name="agent", pos=[0, 0, config.body_height])
    body.add_freejoint(name="agent_free")
    body.add_geom(name="chassis", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=np.asarray(config.chassis_size) / 2, mass=config.chassis_mass,
                  priority=1, condim=3, friction=config.chassis_friction)
    for side, sign in (("left", 1), ("right", -1)):
        wheel_pos = [config.chassis_size[0] / 4, sign * config.track_width / 2,
                     config.wheel_radius - config.body_height]
        wheel = body.add_body(name=side + "_wheel", pos=wheel_pos)
        wheel.add_joint(name=side + "_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0])
        wheel.add_geom(name=side + "_wheel", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[config.wheel_radius, config.wheel_width / 2, 0], zaxis=[0, 1, 0],
                       mass=config.wheel_mass, priority=1, condim=3, friction=config.wheel_friction)
        # motor that holds a wheel speed
        actuator = spec.add_actuator(name=side, target=side + "_joint",
                                     trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_velocity(kv=config.velocity_gain)
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.ctrlrange = [-config.max_wheel_speed, config.max_wheel_speed]
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = [-config.torque_limit, config.torque_limit]
    # ball at the back for balance
    body.add_geom(name="caster", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  pos=[-config.chassis_size[0] / 2, 0, config.caster_radius - config.body_height],
                  size=[config.caster_radius, 0, 0], mass=config.caster_mass,
                  priority=1, condim=3, friction=config.caster_friction)


class Robot:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        self.body_id = model.body("agent").id
        self.qpos_start = model.joint("agent_free").qposadr[0]
        self.dof_start = model.joint("agent_free").dofadr[0]
        self.wheel_dofs = [model.joint(side + "_joint").dofadr[0] for side in ("left", "right")]
        self.actuator_ids = [model.actuator(side).id for side in ("left", "right")]

    def drive(self, action):
        action = np.asarray(action, dtype=float)
        self.data.ctrl[self.actuator_ids] = np.clip(action, -1, 1) * self.config.max_wheel_speed

    def place(self, x, y, yaw):
        self.data.qpos[self.qpos_start:self.qpos_start + 7] = [
            x, y, self.config.body_height, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]  # w, x, y, z
        self.data.qvel[self.dof_start:self.dof_start + 6] = 0

    def position(self):
        return self.data.xpos[self.body_id].copy()

    def rotation(self):
        return self.data.xmat[self.body_id].reshape(3, 3)

    def yaw(self):
        rotation = self.rotation()
        return math.atan2(rotation[1, 0], rotation[0, 0])

    def velocity_body(self):
        """angular then linear velocity in the rover frame"""
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.body_id, velocity, 1)  # 1 = local frame
        return velocity

    def linear_velocity_body(self):
        return self.velocity_body()[3:]

    def angular_velocity_body(self):
        return self.velocity_body()[:3]

    def gravity_body(self):
        """down direction in the rover frame"""
        return -self.rotation()[2]

    def upright(self):
        return float(self.rotation()[2, 2])  # cos of the tilt angle

    def in_view(self, points):
        """which points the camera can see"""
        rotation = self.rotation()
        c = math.cos(self.config.camera_tilt)
        s = math.sin(self.config.camera_tilt)
        tilt = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        camera_axes = rotation @ tilt
        camera_position = self.position() + rotation @ self.config.camera_mount
        in_camera_frame = (np.asarray(points) - camera_position) @ camera_axes
        forward = in_camera_frame[:, 0]
        left = in_camera_frame[:, 1]
        up = in_camera_frame[:, 2]
        half_width, half_height = self.config.camera_tangents
        # in front and inside the fov
        return (forward > 0) & (np.abs(left) <= half_width * forward) & (np.abs(up) <= half_height * forward)

    def wheel_speeds(self):
        return self.data.qvel[self.wheel_dofs].copy()
