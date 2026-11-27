from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from wpimath import ChassisVelocities, Pose2d, Rotation2d, SwerveModuleVelocity, Translation2d

from .config import RobotConfig
from .events import *
from .util import DriveFeedforwards, FlippingUtil, angle_or_zero, calculate_radius, float_lerp, rotation_lerp

if TYPE_CHECKING:
    from .path import PathConstraints, PathPlannerPath


@dataclass
class SwerveModuleTrajectoryState(SwerveModuleVelocity):
    """Swerve module state within a trajectory, including field-relative data."""

    field_angle: Rotation2d = field(default_factory=Rotation2d)
    field_pos: Translation2d = field(default_factory=Translation2d)

    delta_pos: float = 0.0

    def __init__(self):
        """Create a new instance."""
        super().__init__()


@dataclass
class PathPlannerTrajectoryState:
    """State of the robot at one point in a trajectory."""

    time_seconds: float = 0.0
    field_speeds: ChassisVelocities = field(default_factory=ChassisVelocities)
    pose: Pose2d = field(default_factory=Pose2d)
    linear_velocity: float = 0.0
    feedforwards: DriveFeedforwards = None
    heading: Rotation2d = field(default_factory=Rotation2d)

    delta_pos: float = 0.0
    delta_rot: Rotation2d = field(default_factory=Rotation2d)
    module_states: list[SwerveModuleTrajectoryState] = field(default_factory=list)
    constraints: PathConstraints = None
    waypoint_relative_pos: float = 0.0

    def interpolate(self, end_val: PathPlannerTrajectoryState, t: float) -> PathPlannerTrajectoryState:
        """
        Interpolate between this state and the given state

        :param end_val: PathPlannerTrajectoryState to interpolate with
        :param t: Interpolation factor (0.0-1.0)
        :return: Interpolated state
        """
        lerped_state = PathPlannerTrajectoryState()

        lerped_state.time_seconds = float_lerp(self.time_seconds, end_val.time_seconds, t)
        delta_t = lerped_state.time_seconds - self.time_seconds

        if delta_t < 0:
            return end_val.interpolate(self, 1 - t)

        lerped_state.field_speeds = ChassisVelocities(
            float_lerp(self.field_speeds.vx, end_val.field_speeds.vx, t),
            float_lerp(self.field_speeds.vy, end_val.field_speeds.vy, t),
            float_lerp(self.field_speeds.omega, end_val.field_speeds.omega, t),
        )

        lerped_state.heading = self.heading
        lerped_state.linear_velocity = float_lerp(self.linear_velocity, end_val.linear_velocity, t)

        # Integrate the field speeds to get the pose for this interpolated state, since linearly
        # interpolating the pose gives an inaccurate result if the speeds are changing between states
        lerped_x_pos = self.pose.x
        lerped_y_pos = self.pose.y
        int_time = self.time_seconds + 0.01
        while True:
            int_t = (int_time - self.time_seconds) / (lerped_state.time_seconds - self.time_seconds)
            int_linear_vel = float_lerp(self.linear_velocity, lerped_state.linear_velocity, int_t)
            int_vx = int_linear_vel * lerped_state.heading.cos()
            int_vy = int_linear_vel * lerped_state.heading.sin()

            if int_time >= lerped_state.time_seconds - 0.01:
                dt = lerped_state.time_seconds - int_time
                lerped_x_pos += int_vx * dt
                lerped_y_pos += int_vy * dt
                break

            lerped_x_pos += int_vx * 0.01
            lerped_y_pos += int_vy * 0.01

            int_time += 0.01

        lerped_state.pose = Pose2d(
            lerped_x_pos, lerped_y_pos, rotation_lerp(self.pose.rotation(), end_val.pose.rotation(), t)
        )
        lerped_state.feedforwards = self.feedforwards.interpolate(end_val.feedforwards, t)

        return lerped_state

    def reverse(self) -> PathPlannerTrajectoryState:
        """
        Get the state reversed, used for following a trajectory reversed with a differential drivetrain

        :return: The reversed state
        """
        reversed_state = PathPlannerTrajectoryState()

        reversed_state.time_seconds = self.time_seconds
        reversed_speeds = Translation2d(self.field_speeds.vx, self.field_speeds.vy).rotate_by(
            Rotation2d.from_degrees(180)
        )
        reversed_state.field_speeds = ChassisVelocities(reversed_speeds.x, reversed_speeds.y, self.field_speeds.omega)
        reversed_state.pose = Pose2d(self.pose.translation(), self.pose.rotation() + Rotation2d.from_degrees(180))
        reversed_state.linear_velocity = -self.linear_velocity
        reversed_state.feedforwards = self.feedforwards.reverse()
        reversed_state.heading = self.heading + Rotation2d.from_degrees(180)

        return reversed_state

    def flip(self) -> PathPlannerTrajectoryState:
        """
        Flip this trajectory state for the other side of the field, maintaining a blue alliance origin

        :return: This trajectory state flipped to the other side of the field
        """
        flipped = PathPlannerTrajectoryState()

        flipped.time_seconds = self.time_seconds
        flipped.linear_velocity = self.linear_velocity
        flipped.pose = FlippingUtil.flip_field_pose(self.pose)
        flipped.field_speeds = FlippingUtil.flip_field_speeds(self.field_speeds)
        flipped.feedforwards = self.feedforwards.flip()
        flipped.heading = FlippingUtil.flip_field_rotation(self.heading)

        return flipped

    def copy_with_time(self, time: float) -> PathPlannerTrajectoryState:
        """
        Copy this state and change the timestamp

        :param time: The new time to use
        :return: Copied state with the given time
        """
        copy = PathPlannerTrajectoryState()
        copy.time_seconds = time
        copy.field_speeds = self.field_speeds
        copy.pose = self.pose
        copy.linear_velocity = self.linear_velocity
        copy.feedforwards = self.feedforwards
        copy.heading = self.heading
        copy.delta_pos = self.delta_pos
        copy.delta_rot = self.delta_rot
        copy.module_states = self.module_states
        copy.constraints = self.constraints
        copy.waypoint_relative_pos = self.waypoint_relative_pos

        return copy


class PathPlannerTrajectory:
    """Time-parameterized trajectory generated from a path and robot config."""

    _states: list[PathPlannerTrajectoryState]
    _events: list[Event]

    def __init__(
        self,
        path: PathPlannerPath | None,
        starting_speeds: ChassisVelocities | None,
        starting_rotation: Rotation2d | None,
        config: RobotConfig | None,
        states: list[PathPlannerTrajectoryState] = None,
        events: list[Event] = None,
    ):
        """
        Generate a PathPlannerTrajectory. If "states" is provided, the other arguments can be None

        :param path: PathPlannerPath to generate the trajectory for
        :param starting_speeds: Starting speeds of the robot when starting the trajectory
        :param starting_rotation: Starting rotation of the robot when starting the trajectory
        :param config: The RobotConfig describing the robot
        :param states: Pre-generated trajectory states
        :param events: Events for this trajectory
        """

        if states is not None:
            self._states = states
            if events is not None:
                self._events = events
            else:
                self._events = []
        else:
            if path.is_choreo_path():
                traj = path.generate_trajectory(starting_speeds, starting_rotation, config)
                self._states = traj._states
                self._events = traj._events
            else:
                self._states = []
                self._events = []

                # Create all states
                _generate_states(self._states, path, starting_rotation, config)

                # Set the initial module velocities
                field_starting_speeds = starting_speeds.to_field_relative(self._states[0].pose.rotation())
                initial_states = config.to_swerve_module_velocities(starting_speeds)
                for m in range(config.num_modules):
                    self._states[0].module_states[m].velocity = initial_states[m].velocity
                self._states[0].time_seconds = 0.0
                self._states[0].field_speeds = field_starting_speeds
                self._states[0].linear_velocity = math.hypot(field_starting_speeds.vx, field_starting_speeds.vy)

                # Forward pass
                _forward_accel_pass(self._states, config)

                # Set the final module velocities
                end_speed_trans = Translation2d(
                    distance=path.get_goal_end_state().velocity, angle=self._states[-1].heading
                )
                end_field_speeds = ChassisVelocities(end_speed_trans.x, end_speed_trans.y, 0.0)
                end_states = config.to_swerve_module_velocities(
                    end_field_speeds.to_robot_relative(self._states[-1].pose.rotation())
                )
                for m in range(config.num_modules):
                    self._states[-1].module_states[m].velocity = end_states[m].velocity
                self._states[-1].field_speeds = end_field_speeds
                self._states[-1].linear_velocity = path.get_goal_end_state().velocity

                unadded_events: list[Event] = []
                for marker in path.get_event_markers():
                    if marker.command is not None:
                        unadded_events.append(ScheduleCommandEvent(marker.waypoint_relative_pos, marker.command))

                    if marker.end_waypoint_relative_pos >= 0.0:
                        # This marker is zoned
                        if marker.command is not None:
                            unadded_events.append(CancelCommandEvent(marker.end_waypoint_relative_pos, marker.command))
                        unadded_events.append(TriggerEvent(marker.waypoint_relative_pos, marker.trigger_name, True))
                        unadded_events.append(
                            TriggerEvent(marker.end_waypoint_relative_pos, marker.trigger_name, False)
                        )
                    else:
                        unadded_events.append(OneShotTriggerEvent(marker.waypoint_relative_pos, marker.trigger_name))
                for zone in path.get_point_towards_zones():
                    unadded_events.append(PointTowardsZoneEvent(zone.min_waypoint_relative_pos, zone.name, True))
                    unadded_events.append(PointTowardsZoneEvent(zone.max_waypoint_relative_pos, zone.name, False))
                unadded_events.sort(key=lambda e: e.get_timestamp())

                # Reverse pass
                _reverse_accel_pass(self._states, config)

                # Loop back over and calculate time and module torque
                for i in range(1, len(self._states)):
                    prev_state = self._states[i - 1]
                    state = self._states[i]

                    v0 = prev_state.linear_velocity
                    v = state.linear_velocity
                    sum_v = v + v0
                    if abs(sum_v) < 1e-6 or abs(state.delta_pos) < 1e-6:
                        state.time_seconds = prev_state.time_seconds
                        if i != 1:
                            prev_state.feedforwards = self._states[i - 2].feedforwards
                        else:
                            prev_state.feedforwards = DriveFeedforwards.zeros(config.num_modules)
                    else:
                        dt = (2 * state.delta_pos) / sum_v
                        state.time_seconds = prev_state.time_seconds + dt

                        prev_robot_speeds = prev_state.field_speeds.to_robot_relative(prev_state.pose.rotation())
                        robot_speeds = state.field_speeds.to_robot_relative(state.pose.rotation())
                        chassis_accel_x = (robot_speeds.vx - prev_robot_speeds.vx) / dt
                        chassis_accel_y = (robot_speeds.vy - prev_robot_speeds.vy) / dt
                        chassis_force_x = chassis_accel_x * config.mass_kg
                        chassis_force_y = chassis_accel_y * config.mass_kg

                        angular_accel = (robot_speeds.omega - prev_robot_speeds.omega) / dt
                        ang_torque = angular_accel * config.MOI
                        chassis_forces = ChassisVelocities(chassis_force_x, chassis_force_y, ang_torque)

                        wheel_forces = config.chassis_forces_to_wheel_force_vectors(chassis_forces)
                        accel_ff = []
                        linear_force_ff = []
                        torque_current_ff = []
                        force_xff = []
                        force_yff = []
                        for m in range(config.num_modules):
                            wheel_force_dist = wheel_forces[m].norm()
                            applied_force = (
                                0.0
                                if wheel_force_dist <= 1e-6
                                else wheel_force_dist
                                * (angle_or_zero(wheel_forces[m]) - state.module_states[m].angle).cos()
                            )
                            wheel_torque = applied_force * config.module_config.wheel_radius_meters
                            torque_current = wheel_torque / config.module_config.drive_motor.kt

                            accel_ff.append(
                                (state.module_states[m].velocity - prev_state.module_states[m].velocity) / dt
                            )
                            linear_force_ff.append(applied_force)
                            torque_current_ff.append(torque_current)
                            force_xff.append(wheel_forces[m].x)
                            force_yff.append(wheel_forces[m].y)
                        prev_state.feedforwards = DriveFeedforwards(
                            accel_ff, linear_force_ff, torque_current_ff, force_xff, force_yff
                        )

                    # Un-added events have their timestamp set to a waypoint relative position
                    # When adding the event to this trajectory, set its timestamp properly
                    while len(unadded_events) > 0 and abs(
                        unadded_events[0].get_timestamp() - prev_state.waypoint_relative_pos
                    ) <= abs(unadded_events[0].get_timestamp() - state.waypoint_relative_pos):
                        self._events.append(unadded_events.pop(0))
                        self._events[-1].set_timestamp(prev_state.time_seconds)

                while len(unadded_events) != 0:
                    # There are events that need to be added to the last state
                    self._events.append(unadded_events.pop(0))
                    self._events[-1].set_timestamp(self._states[-1].time_seconds)

                # Create feedforwards for the end state
                self._states[-1].feedforwards = DriveFeedforwards.zeros(config.num_modules)

    def get_events(self) -> list[Event]:
        """
        Get all the events to run while following this trajectory

        :return: Events in this trajectory
        """
        return self._events

    def get_states(self) -> list[PathPlannerTrajectoryState]:
        """
        Get all of the pre-generated states in the trajectory

        :return: List of all states
        """
        return self._states

    def get_state(self, index: int) -> PathPlannerTrajectoryState:
        """
        Get the goal state at the given index

        :param index: Index of the state to get
        :return: The state at the given index
        """
        return self._states[index]

    def get_initial_state(self) -> PathPlannerTrajectoryState:
        """
        Get the initial state of the trajectory

        :return: The initial state
        """
        return self.get_state(0)

    def get_end_state(self) -> PathPlannerTrajectoryState:
        """
        Get the end state of the trajectory

        :return: The end state
        """
        return self.get_state(len(self.get_states()) - 1)

    def get_total_time_seconds(self) -> float:
        """
        Get the total run time of the trajectory

        :return: Total run time in seconds
        """
        return self.get_end_state().time_seconds

    def get_initial_pose(self) -> Pose2d:
        """
        Get the initial robot pose at the start of the trajectory

        :return: Pose of the robot at the initial state
        """
        return self.get_initial_state().pose

    def sample(self, time: float) -> PathPlannerTrajectoryState:
        """
        Get the target state at the given point in time along the trajectory

        :param time: The time to sample the trajectory at in seconds
        :return: The target state
        """
        if time <= self.get_initial_state().time_seconds:
            return self.get_initial_state()
        if time >= self.get_total_time_seconds():
            return self.get_end_state()

        low = 1
        high = len(self.get_states()) - 1

        while low != high:
            mid = int((low + high) / 2)
            if self.get_state(mid).time_seconds < time:
                low = mid + 1
            else:
                high = mid

        sample = self.get_state(low)
        prev_sample = self.get_state(low - 1)

        if math.fabs(sample.time_seconds - prev_sample.time_seconds) < 1e-3:
            return sample

        return prev_sample.interpolate(
            sample, (time - prev_sample.time_seconds) / (sample.time_seconds - prev_sample.time_seconds)
        )

    def flip(self) -> PathPlannerTrajectory:
        """
        Flip this trajectory for the other side of the field, maintaining a blue alliance origin

        :return: This trajectory with all states flipped to the other side of the field
        """
        return PathPlannerTrajectory(None, None, None, None, [s.flip() for s in self.get_states()], self.get_events())


def _get_next_rotation_target_idx(path: PathPlannerPath, starting_index: int) -> int:
    """Internal: get next rotation target idx."""
    idx = path.num_points() - 1

    for i in range(starting_index, path.num_points() - 1):
        if path.get_point(i).rotation_target is not None:
            idx = i
            break

    return idx


def _cosine_interpolate(start: Rotation2d, end: Rotation2d, t: float) -> Rotation2d:
    """Internal: cosine interpolate."""
    t2 = (1.0 - math.cos(t * math.pi)) / 2.0
    return rotation_lerp(start, end, t2)


def _desaturate_wheel_velocities(
    module_states: list[SwerveModuleVelocity],
    desired_speeds: ChassisVelocities,
    max_module_speed_mps: float,
    max_translation_speed: float,
    max_rotation_speed: float,
):
    """Internal: desaturate wheel velocities."""
    real_max_speed = 0.0
    for s in module_states:
        real_max_speed = max(real_max_speed, abs(s.velocity))

    if real_max_speed == 0.0:
        return

    translation_pct = 0.0
    if abs(max_translation_speed) > 1e-8:
        translation_pct = (
            math.sqrt(math.pow(desired_speeds.vx, 2) + math.pow(desired_speeds.vy, 2)) / max_translation_speed
        )

    rotation_pct = 0.0
    if abs(max_rotation_speed) > 1e-8:
        rotation_pct = abs(desired_speeds.omega) / abs(max_rotation_speed)

    max_pct = max(translation_pct, rotation_pct)

    scale = min(1.0, max_module_speed_mps / real_max_speed)
    if max_pct > 0.0:
        scale = min(scale, 1.0 / max_pct)

    for s in module_states:
        s.velocity = s.velocity * scale


def _generate_states(
    states: list[PathPlannerTrajectoryState], path: PathPlannerPath, starting_rotation: Rotation2d, config: RobotConfig
):
    """Internal: generate states."""
    prev_rotation_target_idx = 0
    prev_rotation_target_rot = starting_rotation
    next_rotation_target_idx = _get_next_rotation_target_idx(path, 0)
    next_rotation_target_rot = path.get_point(next_rotation_target_idx).rotation_target.target

    for i in range(path.num_points()):
        p = path.get_point(i)

        if i > next_rotation_target_idx:
            prev_rotation_target_idx = next_rotation_target_idx
            prev_rotation_target_rot = next_rotation_target_rot
            next_rotation_target_idx = _get_next_rotation_target_idx(path, i)
            next_rotation_target_rot = path.get_point(next_rotation_target_idx).rotation_target.target

        # Holonomic rotation is interpolated. We use the distance along the path
        # to calculate how much to interpolate since the distribution of path points
        # is not the same along the whole segment
        t = (path.get_point(i).distance_along_path - path.get_point(prev_rotation_target_idx).distance_along_path) / (
            path.get_point(next_rotation_target_idx).distance_along_path
            - path.get_point(prev_rotation_target_idx).distance_along_path
        )
        holonomic_rot = _cosine_interpolate(prev_rotation_target_rot, next_rotation_target_rot, t)

        robot_pose = Pose2d(p.position, holonomic_rot)
        state = PathPlannerTrajectoryState()
        state.pose = robot_pose
        state.constraints = p.constraints
        state.waypoint_relative_pos = p.waypoint_relative_pos

        # Calculate robot heading
        if i != path.num_points() - 1:
            heading_translation = path.get_point(i + 1).position - state.pose.translation()
            if heading_translation.norm() <= 1e-6:
                state.heading = Rotation2d()
            else:
                state.heading = angle_or_zero(heading_translation)
        else:
            state.heading = states[i - 1].heading

        if not config.is_holonomic:
            state.pose = Pose2d(state.pose.translation(), state.heading)

        if i != 0:
            state.delta_pos = state.pose.translation().distance(states[i - 1].pose.translation())
            state.delta_rot = state.pose.rotation() - states[i - 1].pose.rotation()

        for m in range(config.num_modules):
            state.module_states.append(SwerveModuleTrajectoryState())
            state.module_states[m].field_pos = state.pose.translation() + config.module_locations[m].rotate_by(
                state.pose.rotation()
            )

            if i != 0:
                state.module_states[m].delta_pos = state.module_states[m].field_pos.distance(
                    states[i - 1].module_states[m].field_pos
                )

        states.append(state)

    # Calculate module headings
    for i in range(len(states)):
        for m in range(config.num_modules):
            if i != len(states) - 1:
                field_translation = states[i + 1].module_states[m].field_pos - states[i].module_states[m].field_pos
                if field_translation.norm() <= 1e-6:
                    states[i].module_states[m].field_angle = Rotation2d()
                else:
                    states[i].module_states[m].field_angle = angle_or_zero(field_translation)
                states[i].module_states[m].angle = states[i].module_states[m].field_angle - states[i].pose.rotation()
            else:
                states[i].module_states[m].field_angle = states[i - 1].module_states[m].field_angle
                states[i].module_states[m].angle = states[i].module_states[m].field_angle - states[i].pose.rotation()


def _forward_accel_pass(states: list[PathPlannerTrajectoryState], config: RobotConfig):
    """Internal: forward accel pass."""
    for i in range(1, len(states) - 1):
        prev_state = states[i - 1]
        state = states[i]
        next_state = states[i + 1]

        # Calculate the linear force vector and torque acting on the whole robot
        linear_force_vec = Translation2d()
        total_torque = 0.0
        for m in range(config.num_modules):
            last_vel = prev_state.module_states[m].velocity
            # This pass will only be handling acceleration of the robot, meaning that the "torque"
            # acting on the module due to friction and other losses will be fighting the motor
            last_vel_rad_per_sec = last_vel / config.module_config.wheel_radius_meters
            current_draw = min(
                config.module_config.drive_motor.current(last_vel_rad_per_sec, state.constraints.nominal_voltage),
                config.module_config.drive_current_limit,
            )
            available_torque = config.module_config.drive_motor.torque(current_draw) - config.module_config.torque_loss
            available_torque = min(available_torque, config.max_torque_friction)
            force_at_carpet = available_torque / config.module_config.wheel_radius_meters

            force_vec = Translation2d(force_at_carpet, state.module_states[m].field_angle)

            # Add the module force vector to the robot force vector
            linear_force_vec = linear_force_vec + force_vec

            # Calculate the torque this module will apply to the robot
            angle_to_module = angle_or_zero(state.module_states[m].field_pos - state.pose.translation())
            if force_vec.norm() <= 1e-6:
                theta = Rotation2d() - angle_to_module
            else:
                theta = angle_or_zero(force_vec) - angle_to_module
            total_torque += force_at_carpet * config.module_pivot_distance[m] * theta.sin()

        # Use the robot accelerations to calculate how each module should accelerate
        # Even though kinematics is usually used for velocities, it can still
        # convert chassis accelerations to module accelerations
        max_ang_accel = state.constraints.max_angular_acceleration_rps_sq
        angular_accel = min(max(total_torque / config.MOI, -max_ang_accel), max_ang_accel)

        accel_vec = linear_force_vec / config.mass_kg
        max_accel = state.constraints.max_acceleration_mps_sq
        accel = accel_vec.norm()
        if accel > max_accel:
            accel_vec = accel_vec * (max_accel / accel)

        chassis_accel = ChassisVelocities(accel_vec.x, accel_vec.y, angular_accel).to_robot_relative(
            state.pose.rotation()
        )
        accel_states = config.to_swerve_module_velocities(chassis_accel)
        for m in range(config.num_modules):
            module_acceleration = abs(accel_states[m].velocity)

            # Calculate the module velocity at the current state
            # vf^2 = v0^2 + 2ad
            state.module_states[m].velocity = math.sqrt(
                abs(
                    math.pow(prev_state.module_states[m].velocity, 2)
                    + (2 * module_acceleration * state.module_states[m].delta_pos)
                )
            )

            curve_radius = calculate_radius(
                prev_state.module_states[m].field_pos,
                state.module_states[m].field_pos,
                next_state.module_states[m].field_pos,
            )
            # Find the max velocity that would keep the centripetal force under the friction force
            # Fc = M * v^2 / R
            if math.isfinite(curve_radius):
                max_safe_vel = math.sqrt(
                    (config.wheel_friction_force * abs(curve_radius)) / (config.mass_kg / config.num_modules)
                )
                state.module_states[m].velocity = min(state.module_states[m].velocity, max_safe_vel)

        # Go over the modules again to make sure they take the same amount of time to reach the next state
        max_dt = 0.0
        real_max_dt = 0.0
        for m in range(config.num_modules):
            prev_rot_delta = state.module_states[m].angle - prev_state.module_states[m].angle
            mod_vel = state.module_states[m].velocity
            if mod_vel != 0.0:
                dt = next_state.module_states[m].delta_pos / mod_vel

                if math.isfinite(dt):
                    real_max_dt = max(real_max_dt, dt)
                    if abs(prev_rot_delta.degrees()) < 60:
                        max_dt = max(max_dt, dt)

        if max_dt == 0.0:
            max_dt = real_max_dt

        if max_dt > 0:
            # Recalculate all module velocities with the allowed DT
            for m in range(config.num_modules):
                prev_rot_delta = state.module_states[m].angle - prev_state.module_states[m].angle
                if abs(prev_rot_delta.degrees()) >= 60:
                    continue

                state.module_states[m].velocity = next_state.module_states[m].delta_pos / max_dt

        # Use the calculated module velocities to calculate the robot speeds
        desired_speeds = config.to_chassis_velocities(state.module_states)

        max_chassis_vel = state.constraints.max_velocity_mps
        max_chassis_ang_vel = state.constraints.max_angular_velocity_rps

        _desaturate_wheel_velocities(
            state.module_states,
            desired_speeds,
            config.module_config.max_drive_velocity_mps,
            max_chassis_vel,
            max_chassis_ang_vel,
        )

        state.field_speeds = config.to_chassis_velocities(state.module_states).to_field_relative(state.pose.rotation())
        state.linear_velocity = math.hypot(state.field_speeds.vx, state.field_speeds.vy)


def _reverse_accel_pass(states: list[PathPlannerTrajectoryState], config: RobotConfig):
    """Internal: reverse accel pass."""
    for i in range(len(states) - 2, 0, -1):
        state = states[i]
        next_state = states[i + 1]

        # Calculate the linear force vector and torque acting on the whole robot
        linear_force_vec = Translation2d()
        total_torque = 0.0
        for m in range(config.num_modules):
            last_vel = next_state.module_states[m].velocity
            # This pass will only be handling deceleration of the robot, meaning that the "torque"
            # acting on the module due to friction and other losses will not be fighting the motor
            last_vel_rad_per_sec = last_vel / config.module_config.wheel_radius_meters
            current_draw = min(
                config.module_config.drive_motor.current(last_vel_rad_per_sec, state.constraints.nominal_voltage),
                config.module_config.drive_current_limit,
            )
            available_torque = config.module_config.drive_motor.torque(current_draw)
            available_torque = min(available_torque, config.max_torque_friction)
            force_at_carpet = available_torque / config.module_config.wheel_radius_meters

            force_vec = Translation2d(
                force_at_carpet, state.module_states[m].field_angle + Rotation2d.from_degrees(180)
            )

            # Add the module force vector to the robot force vector
            linear_force_vec = linear_force_vec + force_vec

            # Calculate the torque this module will apply to the robot
            angle_to_module = angle_or_zero(state.module_states[m].field_pos - state.pose.translation())
            if force_vec.norm() <= 1e-6:
                theta = Rotation2d() - angle_to_module
            else:
                theta = angle_or_zero(force_vec) - angle_to_module
            total_torque += force_at_carpet * config.module_pivot_distance[m] * theta.sin()

        # Use the robot accelerations to calculate how each module should accelerate
        # Even though kinematics is usually used for velocities, it can still
        # convert chassis accelerations to module accelerations
        max_ang_accel = state.constraints.max_angular_acceleration_rps_sq
        angular_accel = min(max(total_torque / config.MOI, -max_ang_accel), max_ang_accel)

        accel_vec = linear_force_vec / config.mass_kg
        max_accel = state.constraints.max_acceleration_mps_sq
        accel = accel_vec.norm()
        if accel > max_accel:
            accel_vec = accel_vec * (max_accel / accel)

        chassis_accel = ChassisVelocities(accel_vec.x, accel_vec.y, angular_accel).to_robot_relative(
            state.pose.rotation()
        )
        accel_states = config.to_swerve_module_velocities(chassis_accel)
        for m in range(config.num_modules):
            module_acceleration = abs(accel_states[m].velocity)

            # Calculate the module velocity at the current state
            # vf^2 = v0^2 + 2ad
            max_vel = math.sqrt(
                abs(
                    math.pow(next_state.module_states[m].velocity, 2)
                    + (2 * module_acceleration * next_state.module_states[m].delta_pos)
                )
            )
            state.module_states[m].velocity = min(max_vel, state.module_states[m].velocity)

        # Go over the modules again to make sure they take the same amount of time to reach the next state
        max_dt = 0.0
        real_max_dt = 0.0
        for m in range(config.num_modules):
            prev_rot_delta = state.module_states[m].angle - states[i - 1].module_states[m].angle
            mod_vel = state.module_states[m].velocity
            if mod_vel != 0.0:
                dt = next_state.module_states[m].delta_pos / mod_vel

                if math.isfinite(dt):
                    real_max_dt = max(real_max_dt, dt)

                    if abs(prev_rot_delta.degrees()) < 60:
                        max_dt = max(max_dt, dt)

        if max_dt == 0.0:
            max_dt = real_max_dt

        if max_dt > 0:
            # Recalculate all module velocities with the allowed DT
            for m in range(config.num_modules):
                prev_rot_delta = state.module_states[m].angle - states[i - 1].module_states[m].angle
                if abs(prev_rot_delta.degrees()) >= 60:
                    continue

                state.module_states[m].velocity = next_state.module_states[m].delta_pos / max_dt

        # Use the calculated module velocities to calculate the robot speeds
        desired_speeds = config.to_chassis_velocities(state.module_states)

        max_chassis_vel = state.constraints.max_velocity_mps
        max_chassis_ang_vel = state.constraints.max_angular_velocity_rps

        max_chassis_vel = min(max_chassis_vel, state.linear_velocity)
        max_chassis_ang_vel = min(max_chassis_ang_vel, abs(state.field_speeds.omega))

        _desaturate_wheel_velocities(
            state.module_states,
            desired_speeds,
            config.module_config.max_drive_velocity_mps,
            max_chassis_vel,
            max_chassis_ang_vel,
        )

        state.field_speeds = config.to_chassis_velocities(state.module_states).to_field_relative(state.pose.rotation())
        state.linear_velocity = math.hypot(state.field_speeds.vx, state.field_speeds.vy)
