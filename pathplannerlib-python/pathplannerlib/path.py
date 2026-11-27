from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Final

import hal
from commands2 import Command
from wpilib import get_deploy_directory
from wpimath import ChassisVelocities, Pose2d, Rotation2d, Translation2d, input_modulus, units

from .config import RobotConfig
from .events import Event, OneShotTriggerEvent, ScheduleCommandEvent
from .trajectory import PathPlannerTrajectory, PathPlannerTrajectoryState
from .util import (
    DriveFeedforwards,
    FlippingUtil,
    angle_or_zero,
    calculate_radius,
    cubic_lerp,
    float_lerp,
    translation2d_from_json,
)

target_increment: Final[float] = 0.05
target_spacing: Final[float] = 0.2
auto_control_distance_factor: Final[float] = 0.4


@dataclass(frozen=True)
class PathConstraints:
    """
    Kinematic path following constraints

    Args:
        max_velocity_mps (float): Max linear velocity (M/S)
        max_acceleration_mps_sq (float): Max linear acceleration (M/S^2)
        max_angular_velocity_rps (float): Max angular velocity (Rad/S)
        max_angular_acceleration_rps_sq (float): Max angular acceleration (Rad/S^2)
        nominal_voltage (float): Nominal battery voltage (Volts)
        unlimited (bool): Should the constraints be unlimited
    """

    max_velocity_mps: float
    max_acceleration_mps_sq: float
    max_angular_velocity_rps: float
    max_angular_acceleration_rps_sq: float
    nominal_voltage: float = 12.0
    unlimited: bool = False

    @staticmethod
    def from_json(json_dict: dict) -> PathConstraints:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        max_vel = float(json_dict["maxVelocity"])
        max_accel = float(json_dict["maxAcceleration"])
        max_angular_vel = float(json_dict["maxAngularVelocity"])
        max_angular_accel = float(json_dict["maxAngularAcceleration"])
        nominal_voltage = float(json_dict["nominalVoltage"])
        unlimited = bool(json_dict["unlimited"])

        return PathConstraints(
            max_vel,
            max_accel,
            units.degrees_to_radians(max_angular_vel),
            units.degrees_to_radians(max_angular_accel),
            nominal_voltage,
            unlimited,
        )

    @staticmethod
    def unlimited_constraints(nominal_voltage: float) -> PathConstraints:
        """
        Create constraints with no limits.

        :param nominal_voltage: Nominal battery voltage
        :return: Unlimited PathConstraints
        """
        return PathConstraints(float("inf"), float("inf"), float("inf"), float("inf"), nominal_voltage, True)

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, PathConstraints)
            and other.max_velocity_mps == self.max_velocity_mps
            and other.max_acceleration_mps_sq == self.max_acceleration_mps_sq
            and other.max_angular_velocity_rps == self.max_angular_velocity_rps
            and other.max_angular_acceleration_rps_sq == self.max_angular_acceleration_rps_sq
            and other.nominal_voltage == self.nominal_voltage
            and other.unlimited == self.unlimited
        )


@dataclass(frozen=True)
class GoalEndState:
    """
    Describes the goal end state of the robot when finishing a path

    Args:
        velocity (float): The goal end velocity (M/S)
        rotation (Rotation2d): The goal rotation
    """

    velocity: float
    rotation: Rotation2d

    @staticmethod
    def from_json(json_dict: dict) -> GoalEndState:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        vel = float(json_dict["velocity"])
        deg = float(json_dict["rotation"])

        return GoalEndState(vel, Rotation2d.from_degrees(deg))

    def __eq__(self, other):
        """Compare for equality with another object."""
        return isinstance(other, GoalEndState) and other.velocity == self.velocity and other.rotation == self.rotation


@dataclass(frozen=True)
class IdealStartingState:
    """
    Describes the ideal starting state of the robot when starting a path

    Args:
        velocity (float): The ideal starting velocity (M/S)
        rotation (Rotation2d): The ideal starting rotation
    """

    velocity: float
    rotation: Rotation2d

    @staticmethod
    def from_json(json_dict: dict) -> IdealStartingState:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        vel = float(json_dict["velocity"])
        deg = float(json_dict["rotation"])

        return IdealStartingState(vel, Rotation2d.from_degrees(deg))

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, IdealStartingState)
            and other.velocity == self.velocity
            and other.rotation == self.rotation
        )


@dataclass(frozen=True)
class ConstraintsZone:
    """
    A zone on a path with different kinematic constraints

    Args:
        min_waypoint_pos (float): Starting position of the zone
        max_waypoint_pos (float): End position of the zone
        constraints (PathConstraints): PathConstraints to apply within the zone
    """

    min_waypoint_pos: float
    max_waypoint_pos: float
    constraints: PathConstraints

    @staticmethod
    def from_json(json_dict: dict) -> ConstraintsZone:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        min_pos = float(json_dict["minWaypointRelativePos"])
        max_pos = float(json_dict["maxWaypointRelativePos"])
        constraints = PathConstraints.from_json(json_dict["constraints"])

        return ConstraintsZone(min_pos, max_pos, constraints)

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, ConstraintsZone)
            and other.min_waypoint_pos == self.min_waypoint_pos
            and other.max_waypoint_pos == self.max_waypoint_pos
            and other.constraints == self.constraints
        )


@dataclass(frozen=True)
class RotationTarget:
    """
    A target holonomic rotation at a position along a path

    Args:
        waypoint_relative_position (float): Waypoint relative position of this target
        target (Rotation2d): Target rotation
    """

    waypoint_relative_position: float
    target: Rotation2d

    @staticmethod
    def from_json(json_dict: dict) -> RotationTarget:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        pos = float(json_dict["waypointRelativePos"])
        deg = float(json_dict["rotationDegrees"])

        return RotationTarget(pos, Rotation2d.from_degrees(deg))

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, RotationTarget)
            and other.waypoint_relative_position == self.waypoint_relative_position
            and other.target == self.target
        )


@dataclass(frozen=True)
class PointTowardsZone:
    """
    A zone on a path that will force the robot to point towards a position on the field

    Args:
        name (str): The name of this zone. Used for point towards zone triggers
        target_position  (Translation2d): The target field position in meters
        min_waypoint_relative_pos (float): Starting position of the zone
        max_waypoint_relative_pos (float): End position of the zone
        rotation_offset (Rotation2d): A rotation offset to add on top of the angle to the target position. For
            example, if you want the robot to point away from the target position, use a rotation offset of 180 degrees
    """

    name: str
    target_position: Translation2d
    min_waypoint_relative_pos: float
    max_waypoint_relative_pos: float
    rotation_offset: Rotation2d = field(default_factory=Rotation2d)

    @staticmethod
    def from_json(json_dict: dict) -> PointTowardsZone:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        name = str(json_dict["name"])
        target_pos = translation2d_from_json(json_dict["fieldPosition"])
        min_pos = float(json_dict["minWaypointRelativePos"])
        max_pos = float(json_dict["maxWaypointRelativePos"])
        deg = float(json_dict["rotationOffset"])

        return PointTowardsZone(name, target_pos, min_pos, max_pos, Rotation2d.from_degrees(deg))

    def flip(self) -> PointTowardsZone:
        """
        Flip this point towards zone to the other side of the field, maintaining a blue alliance origin

        :return: The flipped zone
        """
        return PointTowardsZone(
            self.name,
            FlippingUtil.flip_field_position(self.target_position),
            self.min_waypoint_relative_pos,
            self.max_waypoint_relative_pos,
            self.rotation_offset,
        )


@dataclass(frozen=True)
class EventMarker:
    """
    Position along the path that will trigger a command when reached

    Args:
        trigger_name (str): The name of the trigger this event marker will control
        waypoint_relative_pos (float): The waypoint relative position of the marker
        end_waypoint_relative_pos (float): The end waypoint relative position of the event's zone.
            A value of -1.0 indicates that this event is not zoned.
        command (Command): The command that should be triggered at this marker. Can be None
    """

    trigger_name: str
    waypoint_relative_pos: float
    end_waypoint_relative_pos: float = -1.0
    command: Command | None = None

    @staticmethod
    def from_json(json_dict: dict) -> EventMarker:
        """
        Create an instance from PathPlanner JSON data.

        :param json_dict: The JSON data
        """
        name = str(json_dict["name"])
        pos = float(json_dict["waypointRelativePos"])
        end_pos = -1.0
        if "endWaypointRelativePos" in json_dict and json_dict["endWaypointRelativePos"] is not None:
            end_pos = float(json_dict["endWaypointRelativePos"])

        command = None
        if json_dict["command"] is not None:
            from .auto import CommandUtil

            command = CommandUtil.command_from_json(json_dict["command"], False, False)
        return EventMarker(name, pos, end_pos, command)

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, EventMarker)
            and other.trigger_name == self.trigger_name
            and other.waypoint_relative_pos == self.waypoint_relative_pos
            and other.end_waypoint_relative_pos == self.end_waypoint_relative_pos
            and other.command == self.command
        )


@dataclass
class PathPoint:
    """
    A point along a pathplanner path

    Args:
        position (Translation2d): Position of the point
        rotation_target (RotationTarget): Rotation target at this point
        constraints (PathConstraints): The constraints at this point
    """

    position: Translation2d
    rotation_target: RotationTarget | None = None
    constraints: PathConstraints | None = None
    distance_along_path: float = 0.0
    max_v: float = float("inf")
    waypoint_relative_pos: float = 0.0

    def flip(self) -> PathPoint:
        """
        Flip this object for the other alliance.

        :return: The flipped copy
        """
        flipped = PathPoint(FlippingUtil.flip_field_position(self.position))
        flipped.distance_along_path = self.distance_along_path
        flipped.max_v = self.max_v
        if self.rotation_target is not None:
            flipped.rotation_target = RotationTarget(
                self.rotation_target.waypoint_relative_position,
                FlippingUtil.flip_field_rotation(self.rotation_target.target),
            )
        flipped.constraints = self.constraints
        flipped.waypoint_relative_pos = self.waypoint_relative_pos
        return flipped

    def __eq__(self, other):
        """Compare for equality with another object."""
        return (
            isinstance(other, PathPoint)
            and other.position == self.position
            and other.holonomic_rotation == self.rotation_target
            and other.constraints == self.constraints
            and other.distance_along_path == self.distance_along_path
            and other.max_v == self.max_v
        )


@dataclass(frozen=True)
class Waypoint:
    """Bezier waypoint with previous/next control points and an anchor."""

    prev_control: Translation2d | None
    anchor: Translation2d
    next_control: Translation2d | None

    def flip(self) -> Waypoint:
        """
        Flip this waypoint to the other side of the field, maintaining a blue alliance origin

        :return: The flipped waypoint
        """
        flipped_prev_control = (
            None if self.prev_control is None else FlippingUtil.flip_field_position(self.prev_control)
        )
        flipped_anchor = FlippingUtil.flip_field_position(self.anchor)
        flipped_next_control = (
            None if self.next_control is None else FlippingUtil.flip_field_position(self.next_control)
        )
        return Waypoint(flipped_prev_control, flipped_anchor, flipped_next_control)

    @staticmethod
    def auto_control_points(
        anchor: Translation2d, heading: Rotation2d, prev_anchor: Translation2d | None, next_anchor: Translation2d | None
    ) -> Waypoint:
        """
        Create a waypoint with auto calculated control points based on the positions of adjacent waypoints.
        This is used internally, and you probably shouldn't use this.

        :param anchor: The anchor point of the waypoint to create
        :param heading: The heading of this waypoint
        :param prev_anchor: The position of the previous anchor point. This can be None for the start point
        :param next_anchor: The position of the next anchor point. This can be None for the end point
        :return: Waypoint with auto calculated control points
        """
        prev_control = None
        next_control = None

        if prev_anchor is not None:
            d = anchor.distance(prev_anchor) * auto_control_distance_factor
            prev_control = anchor - Translation2d(d, heading)
        if next_anchor is not None:
            d = anchor.distance(next_anchor) * auto_control_distance_factor
            next_control = anchor + Translation2d(d, heading)

        return Waypoint(prev_control, anchor, next_control)

    @staticmethod
    def from_json(waypoint_json: dict) -> Waypoint:
        """
        Create a waypoint from JSON

        :param waypoint_json: JSON object representing a waypoint
        :return: The waypoint created from JSON
        """
        anchor = translation2d_from_json(waypoint_json["anchor"])
        prev_control = (
            None if waypoint_json["prevControl"] is None else translation2d_from_json(waypoint_json["prevControl"])
        )
        next_control = (
            None if waypoint_json["nextControl"] is None else translation2d_from_json(waypoint_json["nextControl"])
        )
        return Waypoint(prev_control, anchor, next_control)


class PathPlannerPath:
    """A PathPlanner path defined by waypoints, constraints, events and goal states."""

    _waypoints: list[Waypoint]
    _rotation_targets: list[RotationTarget]
    _point_towards_zones: list[PointTowardsZone]
    _constraint_zones: list[ConstraintsZone]
    _event_markers: list[EventMarker]
    _global_constraints: PathConstraints
    _goal_end_state: GoalEndState
    _ideal_starting_state: IdealStartingState | None
    _all_points: list[PathPoint]
    _reversed: bool

    _is_choreo_path: bool = False
    _ideal_trajectory: PathPlannerTrajectory | None = None

    _instances: int = 0

    _path_cache: dict[str, PathPlannerPath] = {}
    _choreo_path_cache: dict[str, PathPlannerPath] = {}

    prevent_flipping: bool = False
    name: str = ""

    def __init__(
        self,
        waypoints: list[Waypoint],
        constraints: PathConstraints,
        ideal_starting_state: IdealStartingState | None,
        goal_end_state: GoalEndState,
        holonomic_rotations: list[RotationTarget] = None,
        point_towards_zones: list[PointTowardsZone] = None,
        constraint_zones: list[ConstraintsZone] = None,
        event_markers: list[EventMarker] = None,
        is_reversed: bool = False,
    ):
        """
        Create a new path planner path

        :param waypoints: List of waypoints representing the path. For on-the-fly paths, you likely want to use
            waypoints_from_poses to create these.
        :param constraints: The global constraints of the path
        :param ideal_starting_state: The ideal starting state of the path. Can be None if unknown
        :param goal_end_state: The goal end state of the path
        :param holonomic_rotations: List of rotation targets along the path
        :param constraint_zones: List of constraint zones along the path
        :param event_markers: List of event markers along the path
        :param is_reversed: Should the robot follow the path reversed (differential drive only)
        """
        self._waypoints = waypoints
        if holonomic_rotations is None:
            self._rotation_targets = []
        else:
            self._rotation_targets = holonomic_rotations
            self._rotation_targets.sort(key=lambda x: x.waypoint_relative_position)
        if point_towards_zones is None:
            self._point_towards_zones = []
        else:
            self._point_towards_zones = point_towards_zones
        if constraint_zones is None:
            self._constraint_zones = []
        else:
            self._constraint_zones = constraint_zones
        if event_markers is None:
            self._event_markers = []
        else:
            self._event_markers = event_markers
            self._event_markers.sort(key=lambda x: x.waypoint_relative_pos)
        self._global_constraints = constraints
        self._ideal_starting_state = ideal_starting_state
        self._goal_end_state = goal_end_state
        self._reversed = is_reversed
        if len(waypoints) >= 2:
            self._all_points = self._create_path()
            self._precalc_values()

        PathPlannerPath._instances += 1
        hal.report_usage("PathPlanner/PathPlannerPath", PathPlannerPath._instances, "")

    @staticmethod
    def from_path_points(
        path_points: list[PathPoint], constraints: PathConstraints, goal_end_state: GoalEndState
    ) -> PathPlannerPath:
        """
        Create a path with pre-generated points. This should already be a smooth path.

        :param path_points: Path points along the smooth curve of the path
        :param constraints: The global constraints of the path
        :param goal_end_state: The goal end state of the path
        :return: A PathPlannerPath following the given pathpoints
        """
        path = PathPlannerPath([], constraints, None, goal_end_state)
        path._all_points = path_points
        path._precalc_values()

        return path

    @staticmethod
    def from_path_file(path_name: str) -> PathPlannerPath:
        """
        Load a path from a path file in storage

        :param path_name: The name of the path to load
        :return: PathPlannerPath created from the given file name
        """
        if path_name in PathPlannerPath._path_cache:
            return PathPlannerPath._path_cache[path_name]

        file_path = os.path.join(get_deploy_directory(), "pathplanner", "paths", path_name + ".path")

        with open(file_path, "r") as f:
            path_json = json.loads(f.read())

            version = str(path_json["version"])
            versions = version.split(".")

            if versions[0] != "2025":
                raise RuntimeError(
                    "Incompatible file version for '"
                    + path_name
                    + ".path'. Actual: '"
                    + version
                    + "' Expected: '2025.X'"
                )

            path = PathPlannerPath._from_json(path_json)
            PathPlannerPath._path_cache[path_name] = path
            return path

    @staticmethod
    def from_choreo_trajectory(trajectory_name: str, split_index: int = None) -> PathPlannerPath:
        """
        Load a Choreo trajectory as a PathPlannerPath

        :param trajectory_name: The name of the Choreo trajectory to load. This should be just the name of the trajectory. The trajectories must be located in the "deploy/choreo" directory.
        :param split_index: The index of the split to use
        :return: PathPlannerPath created from the given Choreo trajectory file
        """
        if split_index is not None:
            cache_name = trajectory_name + "." + str(split_index)

            if cache_name in PathPlannerPath._choreo_path_cache:
                return PathPlannerPath._choreo_path_cache[cache_name]

            # Path is not in the cache, load the main trajectory to load all splits
            PathPlannerPath._load_choreo_trajectory_into_cache(trajectory_name)

            return PathPlannerPath._choreo_path_cache[cache_name]

        if trajectory_name in PathPlannerPath._choreo_path_cache:
            return PathPlannerPath._choreo_path_cache[trajectory_name]

        dot_idx = trajectory_name.rfind(".")
        split_idx = -1
        if dot_idx != -1:
            split_str = trajectory_name[dot_idx + 1 :]
            split_idx = int(split_str) if split_str.isdecimal() else -1

        if split_idx != -1:
            # The traj name includes a split index
            PathPlannerPath._load_choreo_trajectory_into_cache(trajectory_name[:dot_idx])
        else:
            # The traj name does not include a split index
            PathPlannerPath._load_choreo_trajectory_into_cache(trajectory_name)

        return PathPlannerPath._choreo_path_cache[trajectory_name]

    @staticmethod
    def _load_choreo_trajectory_into_cache(trajectory_name: str) -> None:
        """Internal: load choreo trajectory into cache."""
        file_path = os.path.join(get_deploy_directory(), "choreo", trajectory_name + ".traj")

        with open(file_path, "r") as f:
            f_json = json.loads(f.read())

            version = 0

            try:
                version = int(f_json["version"])
            except ValueError:
                # Assume version 0
                pass

            if version > 3:
                raise RuntimeError(
                    "Incompatible file version for '"
                    + trajectory_name
                    + ".traj'. Actual: '"
                    + str(version)
                    + "' Expected: <= 3"
                )

            traj_json = f_json["trajectory"]

            full_traj_states = []
            for s in traj_json["samples"]:
                state = PathPlannerTrajectoryState()

                time = float(s["t"])
                x_pos = float(s["x"])
                y_pos = float(s["y"])
                rotation_rad = float(s["heading"])
                x_vel = float(s["vx"])
                y_vel = float(s["vy"])
                angular_vel_rps = float(s["omega"])

                fx = s["fx"]
                fy = s["fy"]
                forces_x = []
                forces_y = []
                for i in range(len(fx)):
                    forces_x.append(float(fx[i]))
                    forces_y.append(float(fy[i]))

                state.time_seconds = time
                state.linear_velocity = math.hypot(x_vel, y_vel)
                state.pose = Pose2d(x_pos, y_pos, rotation_rad)
                state.field_speeds = ChassisVelocities(x_vel, y_vel, angular_vel_rps)
                if abs(state.linear_velocity) > 1e-6:
                    state.heading = Rotation2d(state.field_speeds.vx, state.field_speeds.vy)

                # The module forces are field relative, rotate them to be robot relative
                for i in range(len(forces_x)):
                    rotated = Translation2d(forces_x[i], forces_y[i]).rotate_by(-state.pose.rotation())
                    forces_x[i] = rotated.x
                    forces_y[i] = rotated.y

                # All other feedforwards besides X and Y components will be zeros because they cannot be
                # calculated without RobotConfig
                state.feedforwards = DriveFeedforwards(
                    [0.0] * len(forces_x), [0.0] * len(forces_x), [0.0] * len(forces_x), forces_x, forces_y
                )

                full_traj_states.append(state)

            full_events: list[Event] = []
            if "events" in f_json:
                for marker_json in f_json["events"]:
                    name = str(marker_json["name"])

                    from_json = marker_json["from"]
                    from_offset_json = from_json["offset"]
                    from_target_timestamp = float(from_json["targetTimestamp"])
                    from_offset = float(from_offset_json["val"])
                    from_timestamp = from_target_timestamp + from_offset

                    full_events.append(OneShotTriggerEvent(from_timestamp, name))

                    if marker_json["event"] is not None:
                        from .auto import CommandUtil

                        event_command = CommandUtil.command_from_json(marker_json["event"], True, False)
                        full_events.append(ScheduleCommandEvent(from_timestamp, event_command))
            full_events.sort(key=lambda e: e.get_timestamp())

            # Add the full path to the cache
            full_path = PathPlannerPath(
                [],
                PathConstraints.unlimited_constraints(12.0),
                None,
                GoalEndState(full_traj_states[-1].linear_velocity, full_traj_states[-1].pose.rotation()),
            )
            full_path._ideal_starting_state = IdealStartingState(
                math.hypot(full_traj_states[0].field_speeds.vx, full_traj_states[0].field_speeds.vy),
                full_traj_states[0].pose.rotation(),
            )
            full_path_points = [PathPoint(state.pose.translation()) for state in full_traj_states]
            full_path._all_points = full_path_points
            full_path._is_choreo_path = True
            full_path._ideal_trajectory = PathPlannerTrajectory(
                None, None, None, None, states=full_traj_states, events=full_events
            )
            full_path.name = trajectory_name
            PathPlannerPath._choreo_path_cache[trajectory_name] = full_path

            splits_json = traj_json["splits"]
            splits = [int(s) for s in splits_json]
            if len(splits) == 0 or int(splits[0]) != 0:
                splits.insert(0, 0)

            for i in range(len(splits)):
                name = trajectory_name + "." + str(i)
                states = []

                split_start_idx = splits[i]

                split_end_idx = len(full_traj_states)
                if i < len(splits) - 1:
                    split_end_idx = splits[i + 1]

                start_time = full_traj_states[split_start_idx].time_seconds
                end_time = full_traj_states[split_end_idx - 1].time_seconds
                for s in range(split_start_idx, split_end_idx):
                    states.append(full_traj_states[s].copy_with_time(full_traj_states[s].time_seconds - start_time))

                events: list[Event] = []
                for original_event in full_events:
                    if start_time <= original_event.get_timestamp() < end_time:
                        events.append(original_event.copy_with_time(original_event.get_timestamp() - start_time))

                path = PathPlannerPath(
                    [],
                    PathConstraints.unlimited_constraints(12.0),
                    None,
                    GoalEndState(states[-1].linear_velocity, states[-1].pose.rotation()),
                )
                path._ideal_starting_state = IdealStartingState(
                    math.hypot(states[0].field_speeds.vx, states[0].field_speeds.vy), states[0].pose.rotation()
                )
                path_points = [PathPoint(state.pose.translation()) for state in states]
                path._all_points = path_points
                path._is_choreo_path = True
                path._ideal_trajectory = PathPlannerTrajectory(None, None, None, None, states=states, events=events)
                path.name = name
                PathPlannerPath._choreo_path_cache[name] = path

    @staticmethod
    def clear_path_cache():
        """
        Clear the cache of previously loaded paths.
        :return:
        """
        PathPlannerPath._path_cache.clear()
        PathPlannerPath._choreo_path_cache.clear()

    @staticmethod
    def waypoints_from_poses(poses: list[Pose2d]) -> list[Waypoint]:
        """
        Create the bezier waypoints necessary to create a path using a list of poses

        :param poses: List of poses. Each pose represents one waypoint.
        :return: Bézier curve waypoints
        """
        if len(poses) < 2:
            raise ValueError("Not enough poses")

        # First pose
        waypoints = [
            Waypoint.auto_control_points(poses[0].translation(), poses[0].rotation(), None, poses[1].translation())
        ]

        # Middle poses
        for i in range(1, len(poses) - 1):
            waypoints.append(
                Waypoint.auto_control_points(
                    poses[i].translation(), poses[i].rotation(), poses[i - 1].translation(), poses[i + 1].translation()
                )
            )

        # Last pose
        waypoints.append(
            Waypoint.auto_control_points(poses[-1].translation(), poses[-1].rotation(), poses[-2].translation(), None)
        )

        return waypoints

    def get_all_path_points(self) -> list[PathPoint]:
        """
        Get all the path points in this path

        :return: Path points in the path
        """
        return self._all_points

    def num_points(self) -> int:
        """
        Get the number of points in this path

        :return: Number of points in the path
        """
        return len(self._all_points)

    def get_point(self, index: int) -> PathPoint:
        """
        Get a specific point along this path

        :param index: Index of the point to get
        :return: The point at the given index
        """
        return self._all_points[index]

    def get_global_constraints(self) -> PathConstraints:
        """
        Get the global constraints for this path

        :return: Global constraints that apply to this path
        """
        return self._global_constraints

    def get_goal_end_state(self) -> GoalEndState:
        """
        Get the goal end state of this path

        :return: The goal end state
        """
        return self._goal_end_state

    def get_ideal_starting_state(self) -> IdealStartingState | None:
        """
        Get the ideal starting state of this path

        :return: The ideal starting state
        """
        return self._ideal_starting_state

    def get_event_markers(self) -> list[EventMarker]:
        """
        Get all the event markers for this path

        :return: The event markers for this path
        """
        return self._event_markers

    def is_reversed(self) -> bool:
        """
        Should the path be followed reversed (differential drive only)

        :return: True if reversed
        """
        return self._reversed

    def get_starting_differential_pose(self) -> Pose2d:
        """
        Get the differential pose for the start point of this path

        :return: Pose at the path's starting point
        """
        start_pos = self.get_point(0).position
        heading = self.get_initial_heading()

        if self._reversed:
            heading = Rotation2d.from_degrees(input_modulus(heading.degrees() + 180, -180, 180))

        return Pose2d(start_pos, heading)

    def get_starting_holonomic_pose(self) -> Pose2d | None:
        """
        Get the holonomic pose for the start point of this path. If the path does not have an ideal
        starting state, this will return None.

        :return: The ideal starting pose if an ideal starting state is present, None otherwise
        """
        if self._ideal_starting_state is None:
            return None

        start_pos = self.get_point(0).position
        rotation = self._ideal_starting_state.rotation

        return Pose2d(start_pos, rotation)

    def is_choreo_path(self) -> bool:
        """
        Check if this path is loaded from a Choreo trajectory

        :return: True if this path is from choreo, false otherwise
        """
        return self._is_choreo_path

    def generate_trajectory(
        self, starting_speeds: ChassisVelocities, starting_rotation: Rotation2d, config: RobotConfig
    ) -> PathPlannerTrajectory:
        """
        Generate a trajectory for this path.

        :param starting_speeds: The robot-relative starting speeds.
        :param starting_rotation: The starting rotation of the robot.
        :param config: The robot configuration
        :return: The generated trajectory.
        """
        if self._is_choreo_path:
            return self._ideal_trajectory
        else:
            return PathPlannerTrajectory(self, starting_speeds, starting_rotation, config)

    def flip_path(self) -> PathPlannerPath:
        """
        Flip a path to the other side of the field, maintaining a global blue alliance origin
        :return: The flipped path
        """
        flipped_traj = None
        if self._ideal_trajectory is not None:
            # Flip the ideal trajectory
            flipped_traj = self._ideal_trajectory.flip()

        flipped_end_state = GoalEndState(
            self._goal_end_state.velocity, FlippingUtil.flip_field_rotation(self._goal_end_state.rotation)
        )
        path = PathPlannerPath([], self._global_constraints, None, flipped_end_state)
        path._all_points = [p.flip() for p in self._all_points]
        path._bezier_points = [w.flip() for w in self._waypoints]
        path._rotation_targets = [
            RotationTarget(t.waypoint_relative_position, FlippingUtil.flip_field_rotation(t.target))
            for t in self._rotation_targets
        ]
        path._point_towards_zones = [z.flip() for z in self._point_towards_zones]
        path._constraint_zones = self._constraint_zones
        path._event_markers = self._event_markers
        if self._ideal_starting_state is not None:
            path._ideal_starting_state = IdealStartingState(
                self._ideal_starting_state.velocity,
                FlippingUtil.flip_field_rotation(self._ideal_starting_state.rotation),
            )
        path._reversed = self._reversed
        path._is_choreo_path = self._is_choreo_path
        path._ideal_trajectory = flipped_traj
        path.prevent_flipping = self.prevent_flipping
        path.name = self.name

        return path

    @staticmethod
    def _mirror_translation(translation: Translation2d) -> Translation2d:
        """Internal: mirror translation."""
        return Translation2d(translation.x, FlippingUtil.field_size_y - translation.y)

    def mirror_path(self) -> PathPlannerPath:
        """
        Mirror a path to the other side of the current alliance. For example, if this path is on the
        right of the blue alliance side of the field, it will be mirrored to the left of the blue
        alliance side of the field.
        :return: The mirrored path
        """
        path = PathPlannerPath([], PathConstraints(0, 0, 0, 0), None, GoalEndState(0, Rotation2d()))

        mirrored_traj = None
        if self._ideal_trajectory is not None:
            traj = self._ideal_trajectory
            # Flip the ideal trajectory
            mirrored_traj = PathPlannerTrajectory(
                None,
                None,
                None,
                None,
                states=[
                    PathPlannerTrajectoryState(
                        time_seconds=s.time_seconds,
                        linear_velocity=s.linear_velocity,
                        pose=Pose2d(self._mirror_translation(s.pose.translation()), -s.pose.rotation()),
                        field_speeds=ChassisVelocities(s.field_speeds.vx, -s.field_speeds.vy, -s.field_speeds.omega),
                        feedforwards=DriveFeedforwards(
                            accelerations_mps=[
                                s.feedforwards.accelerations_mps[1],
                                s.feedforwards.accelerations_mps[0],
                                s.feedforwards.accelerations_mps[3],
                                s.feedforwards.accelerations_mps[2],
                            ],
                            forces_newtons=[
                                s.feedforwards.forces_newtons[1],
                                s.feedforwards.forces_newtons[0],
                                s.feedforwards.forces_newtons[3],
                                s.feedforwards.forces_newtons[2],
                            ],
                            torque_currents_amps=[
                                s.feedforwards.torque_currents_amps[1],
                                s.feedforwards.torque_currents_amps[0],
                                s.feedforwards.torque_currents_amps[3],
                                s.feedforwards.torque_currents_amps[2],
                            ],
                            robot_relative_forces_x_newtons=[
                                s.feedforwards.robot_relative_forces_x_newtons[1],
                                s.feedforwards.robot_relative_forces_x_newtons[0],
                                s.feedforwards.robot_relative_forces_x_newtons[3],
                                s.feedforwards.robot_relative_forces_x_newtons[2],
                            ],
                            robot_relative_forces_y_newtons=[
                                s.feedforwards.robot_relative_forces_y_newtons[1],
                                s.feedforwards.robot_relative_forces_y_newtons[0],
                                s.feedforwards.robot_relative_forces_y_newtons[3],
                                s.feedforwards.robot_relative_forces_y_newtons[2],
                            ],
                        )
                        if len(s.feedforwards.accelerations_mps) == 4
                        else DriveFeedforwards(
                            accelerations_mps=[
                                s.feedforwards.accelerations_mps[1],
                                s.feedforwards.accelerations_mps[0],
                            ],
                            forces_newtons=[s.feedforwards.forces_newtons[1], s.feedforwards.forces_newtons[0]],
                            torque_currents_amps=[
                                s.feedforwards.torque_currents_amps[1],
                                s.feedforwards.torque_currents_amps[0],
                            ],
                            robot_relative_forces_x_newtons=[
                                s.feedforwards.robot_relative_forces_x_newtons[1],
                                s.feedforwards.robot_relative_forces_x_newtons[0],
                            ],
                            robot_relative_forces_y_newtons=[
                                s.feedforwards.robot_relative_forces_y_newtons[1],
                                s.feedforwards.robot_relative_forces_y_newtons[0],
                            ],
                        )
                        if len(s.feedforwards.accelerations_mps) == 2
                        else s.feedforwards,
                        heading=-s.heading,
                    )
                    for s in traj.get_states()
                ],
                events=traj.get_events(),
            )

        path._waypoints = [
            Waypoint(
                prev_control=self._mirror_translation(w.prev_control) if w.prev_control is not None else None,
                anchor=self._mirror_translation(w.anchor),
                next_control=self._mirror_translation(w.next_control) if w.next_control is not None else None,
            )
            for w in self._waypoints
        ]
        path._rotation_targets = [
            RotationTarget(t.waypoint_relative_position, -t.target) for t in self._rotation_targets
        ]
        path._point_towards_zones = [
            PointTowardsZone(
                z.name,
                self._mirror_translation(z.target_position),
                z.min_waypoint_relative_pos,
                z.max_waypoint_relative_pos,
                z.rotation_offset,
            )
            for z in self._point_towards_zones
        ]
        path._constraint_zones = self._constraint_zones
        path._event_markers = self._event_markers
        path._global_constraints = self._global_constraints
        if self._ideal_starting_state is not None:
            path._ideal_starting_state = IdealStartingState(
                self._ideal_starting_state.velocity, -self._ideal_starting_state.rotation
            )
        else:
            path._ideal_starting_state = None
        path._goal_end_state = GoalEndState(self._goal_end_state.velocity, -self._goal_end_state.rotation)

        path._all_points = [PathPoint(self._mirror_translation(p.position)) for p in self._all_points]
        for i, p in enumerate(self._all_points):
            new_point = path._all_points[i]
            new_point.distance_along_path = p.distance_along_path
            new_point.max_v = p.max_v
            if p.rotation_target is not None:
                new_point.rotation_target = RotationTarget(
                    p.rotation_target.waypoint_relative_position, -p.rotation_target.target
                )
            new_point.constraints = p.constraints
            new_point.waypoint_relative_pos = p.waypoint_relative_pos
        path._reversed = self._reversed
        path._is_choreo_path = self._is_choreo_path
        path._ideal_trajectory = mirrored_traj
        path.prevent_flipping = self.prevent_flipping
        path.name = self.name

        return path

    def get_path_poses(self) -> list[Pose2d]:
        """
        Get a list of poses representing every point in this path.
        This can be used to display a path on a field 2d widget, for example.

        :return: List of poses for each point in this path
        """
        return [Pose2d(p.position, Rotation2d()) for p in self._all_points]

    def get_initial_heading(self) -> Rotation2d:
        """
        Get the initial heading, or direction of travel, at the start of the path.

        :return: Initial heading
        """
        return angle_or_zero(self.get_point(1).position - self.get_point(0).position)

    def get_ideal_trajectory(self, robot_config: RobotConfig) -> PathPlannerTrajectory | None:
        """
        If possible, get the ideal trajectory for this path. This trajectory can be used if the robot
        is currently near the start of the path and at the ideal starting state. If there is no ideal
        starting state, there can be no ideal trajectory.

        :param robot_config: The config to generate the ideal trajectory with if it has not already been generated
        :return: The ideal trajectory if it exists, None otherwise
        """
        if self._ideal_trajectory is None and self._ideal_starting_state is not None:
            # The ideal starting state is known, generate the ideal trajectory
            heading = self.get_initial_heading()
            field_speeds = Translation2d(self._ideal_starting_state.velocity, heading)
            starting_speeds = ChassisVelocities(field_speeds.x, field_speeds.y, 0.0).to_robot_relative(heading)
            self._ideal_trajectory = self.generate_trajectory(
                starting_speeds, self._ideal_starting_state.rotation, robot_config
            )

        return self._ideal_trajectory

    def get_waypoints(self) -> list[Waypoint]:
        """
        Get the waypoints for this path

        :return: List of this path's waypoints
        """
        return self._waypoints

    def get_rotation_targets(self) -> list[RotationTarget]:
        """
        Get the rotation targets for this path

        :return: List of this path's rotation targets
        """
        return self._rotation_targets

    def get_point_towards_zones(self) -> list[PointTowardsZone]:
        """
        Get the point towards zones for this path

        :return: List of this path's point towards zones
        """
        return self._point_towards_zones

    def get_constraint_zones(self) -> list[ConstraintsZone]:
        """
        Get the constraint zones for this path

        :return: List of this path's constraint zones
        """
        return self._constraint_zones

    def _constraints_for_waypoint_pos(self, pos: float) -> PathConstraints:
        """Internal: constraints for waypoint pos."""
        for z in self._constraint_zones:
            if z.min_waypoint_pos <= pos <= z.max_waypoint_pos:
                return z.constraints

        # Check if constraints should be unlimited
        if self._global_constraints.unlimited:
            return PathConstraints.unlimited_constraints(self._global_constraints.nominal_voltage)

        return self._global_constraints

    def _point_zone_for_waypoint_pos(self, pos: float) -> PointTowardsZone | None:
        """Internal: point zone for waypoint pos."""
        for z in self._point_towards_zones:
            if z.min_waypoint_relative_pos <= pos <= z.max_waypoint_relative_pos:
                return z
        return None

    def _sample_path(self, waypoint_relative_pos: float) -> Translation2d:
        """Internal: sample path."""
        pos = min(max(waypoint_relative_pos, 0.0), len(self._waypoints) - 1)

        i = int(pos)
        if i == len(self._waypoints) - 1:
            i -= 1

        t = pos - i

        p1 = self._waypoints[i].anchor
        p2 = self._waypoints[i].next_control
        p3 = self._waypoints[i + 1].prev_control
        p4 = self._waypoints[i + 1].anchor
        return cubic_lerp(p1, p2, p3, p4, t)

    @staticmethod
    def _from_json(path_json: dict) -> PathPlannerPath:
        """Internal: from json."""
        waypoints = [Waypoint.from_json(w) for w in path_json["waypoints"]]
        global_constraints = PathConstraints.from_json(path_json["globalConstraints"])
        goal_end_state = GoalEndState.from_json(path_json["goalEndState"])
        ideal_starting_state = IdealStartingState.from_json(path_json["idealStartingState"])
        is_reversed = bool(path_json["reversed"])
        rotation_targets = [RotationTarget.from_json(rot_json) for rot_json in path_json["rotationTargets"]]
        point_towards_zones = (
            [PointTowardsZone.from_json(zone_json) for zone_json in path_json["pointTowardsZones"]]
            if "pointTowardsZones" in path_json
            else []
        )
        constraint_zones = [ConstraintsZone.from_json(zone_json) for zone_json in path_json["constraintZones"]]
        event_markers = [EventMarker.from_json(marker_json) for marker_json in path_json["eventMarkers"]]

        return PathPlannerPath(
            waypoints,
            global_constraints,
            ideal_starting_state,
            goal_end_state,
            rotation_targets,
            point_towards_zones,
            constraint_zones,
            event_markers,
            is_reversed,
        )

    @staticmethod
    def _point_from_json(point_json: dict) -> Translation2d:
        """Internal: point from json."""
        x = float(point_json["x"])
        y = float(point_json["y"])

        return Translation2d(x, y)

    def _create_path(self) -> list[PathPoint]:
        """Internal: create path."""
        if len(self._waypoints) < 2:
            raise ValueError("A path must have at least 2 waypoints")

        unadded_targets = [r for r in self._rotation_targets]
        points = []
        num_segments = len(self._waypoints) - 1

        # Add the first path point
        points.append(PathPoint(self._sample_path(0.0), None, self._constraints_for_waypoint_pos(0.0)))
        points[-1].waypoint_relative_pos = 0.0

        pos = target_increment
        while pos < num_segments:
            position = self._sample_path(pos)

            distance = points[-1].position.distance(position)
            if distance <= 0.01:
                pos = min(pos + target_increment, num_segments)
                continue

            prev_waypoint_pos = pos - target_increment

            delta = distance - target_spacing
            if delta > target_spacing * 0.25:
                # Points are too far apart, increment t by correct amount
                correct_increment = (target_spacing * target_increment) / distance
                pos = pos - target_increment + correct_increment

                position = self._sample_path(pos)

                if points[-1].position.distance(position) - target_spacing > target_spacing * 0.25:
                    # Points are still too far apart.Probably because of weird control
                    # point placement.Just cut the correct increment in half and hope for the best
                    pos = pos - (correct_increment * 0.5)
                    position = self._sample_path(pos)
            elif delta < -target_spacing * 0.25:
                # Points are too close, increment waypoint relative pos by correct amount
                correct_increment = (target_spacing * target_increment) / distance
                pos = pos - target_increment + correct_increment

                position = self._sample_path(pos)

                if points[-1].position.distance(position) - target_spacing < -target_spacing * 0.25:
                    # Points are still too close. Probably because of weird control
                    # point placement. Just cut the correct increment in half and hope for the best
                    pos = pos + (correct_increment * 0.5)
                    position = self._sample_path(pos)

            # Add rotation targets
            target: RotationTarget | None = None
            prev_point = points[-1]

            while (
                len(unadded_targets) > 0 and prev_waypoint_pos <= unadded_targets[0].waypoint_relative_position <= pos
            ):
                if abs(unadded_targets[0].waypoint_relative_position - prev_waypoint_pos) < 0.001:
                    # Close enough to prev pos
                    prev_point.rotation_target = unadded_targets.pop(0)
                elif abs(unadded_targets[0].waypoint_relative_position - pos) < 0.001:
                    # Close enough to next pos
                    target = unadded_targets.pop(0)
                else:
                    # We should insert a point at the exact position
                    t = unadded_targets.pop(0)
                    points.append(
                        PathPoint(
                            self._sample_path(t.waypoint_relative_position),
                            t,
                            self._constraints_for_waypoint_pos(t.waypoint_relative_position),
                        )
                    )
                    points[-1].waypoint_relative_pos = t.waypoint_relative_position

            points.append(PathPoint(position, target, self._constraints_for_waypoint_pos(pos)))
            points[-1].waypoint_relative_pos = pos
            pos = min(pos + target_increment, num_segments)

        # Keep trying to add the end point until its close enough to the prev point
        true_increment = num_segments - (pos - target_increment)
        pos = num_segments
        invalid = True
        while invalid:
            position = self._sample_path(pos)

            distance = points[-1].position.distance(position)
            if distance <= 0.01:
                if len(points) < 2:
                    points.append(PathPoint(position, None, self._constraints_for_waypoint_pos(pos)))
                    points[-1].waypoint_relative_pos = pos
                break

            prev_pos = pos - true_increment

            delta = distance - target_spacing
            if delta > target_spacing * 0.25:
                # Points are too far apart, increment t by correct amount
                correct_increment = (target_spacing * target_increment) / distance
                pos = pos - target_increment + correct_increment
                true_increment = correct_increment

                position = self._sample_path(pos)

                if points[-1].position.distance(position) - target_spacing > target_spacing * 0.25:
                    # Points are still too far apart.Probably because of weird control
                    # point placement.Just cut the correct increment in half and hope for the best
                    pos = pos - (correct_increment * 0.5)
                    true_increment = correct_increment * 0.5
                    position = self._sample_path(pos)
                else:
                    invalid = False

            # Add a rotation target to the previous point if it is closer to it than
            # the current point
            if len(unadded_targets) > 0:
                if abs(unadded_targets[0].waypoint_relative_position - prev_pos) <= abs(
                    unadded_targets[0].waypoint_relative_position - pos
                ):
                    points[-1].rotation_target = unadded_targets.pop(0)

            points.append(PathPoint(position, None, self._constraints_for_waypoint_pos(pos)))
            points[-1].waypoint_relative_pos = pos
            pos = num_segments

        for i in range(1, len(points) - 1):
            # Set the rotation target for point towards zones
            point_zone = self._point_zone_for_waypoint_pos(points[i].waypoint_relative_pos)
            if point_zone is not None:
                angle_to_target = angle_or_zero(point_zone.target_position - points[i].position)
                rotation = angle_to_target + point_zone.rotation_offset
                points[i].rotation_target = RotationTarget(points[i].waypoint_relative_pos, rotation)

            curve_radius = calculate_radius(points[i - 1].position, points[i].position, points[i + 1].position)

            if not math.isfinite(curve_radius):
                continue

            if abs(curve_radius) < 0.25:
                # Curve radius is too tight for default spacing, insert 4 more points
                before1_waypoint_pos = float_lerp(
                    points[i - 1].waypoint_relative_pos, points[i].waypoint_relative_pos, 0.33
                )
                before2_waypoint_pos = float_lerp(
                    points[i - 1].waypoint_relative_pos, points[i].waypoint_relative_pos, 0.67
                )
                after1_waypoint_pos = float_lerp(
                    points[i].waypoint_relative_pos, points[i + 1].waypoint_relative_pos, 0.33
                )
                after2_waypoint_pos = float_lerp(
                    points[i].waypoint_relative_pos, points[i + 1].waypoint_relative_pos, 0.67
                )

                before1 = PathPoint(
                    self._sample_path(before1_waypoint_pos),
                    None,
                    self._constraints_for_waypoint_pos(before1_waypoint_pos),
                )
                before1.waypoint_relative_pos = before1_waypoint_pos
                before2 = PathPoint(
                    self._sample_path(before2_waypoint_pos),
                    None,
                    self._constraints_for_waypoint_pos(before2_waypoint_pos),
                )
                before2.waypoint_relative_pos = before2_waypoint_pos
                after1 = PathPoint(
                    self._sample_path(after1_waypoint_pos),
                    None,
                    self._constraints_for_waypoint_pos(after1_waypoint_pos),
                )
                after1.waypoint_relative_pos = after1_waypoint_pos
                after2 = PathPoint(
                    self._sample_path(after2_waypoint_pos),
                    None,
                    self._constraints_for_waypoint_pos(after2_waypoint_pos),
                )
                after2.waypoint_relative_pos = after2_waypoint_pos

                points.insert(i, before2)
                points.insert(i, before1)
                points.insert(i + 3, after2)
                points.insert(i + 3, after1)
                i += 4
            elif abs(curve_radius) < 0.5:
                # Curve radius is too tight for default spacing, insert 2 more points
                before_waypoint_pos = float_lerp(
                    points[i - 1].waypoint_relative_pos, points[i].waypoint_relative_pos, 0.5
                )
                after_waypoint_pos = float_lerp(
                    points[i].waypoint_relative_pos, points[i + 1].waypoint_relative_pos, 0.5
                )

                before = PathPoint(
                    self._sample_path(before_waypoint_pos),
                    None,
                    self._constraints_for_waypoint_pos(before_waypoint_pos),
                )
                before.waypoint_relative_pos = before_waypoint_pos
                after = PathPoint(
                    self._sample_path(after_waypoint_pos), None, self._constraints_for_waypoint_pos(after_waypoint_pos)
                )
                after.waypoint_relative_pos = after_waypoint_pos

                points.insert(i, before)
                points.insert(i + 2, after)
                i += 2

        return points

    def _precalc_values(self) -> None:
        """Internal: precalc values."""
        if self.num_points() > 0:
            for i in range(self.num_points()):
                point = self.get_point(i)

                if point.constraints is None:
                    point.constraints = self._global_constraints

                curve_radius = self._get_curve_radius_at_point(i)

                if math.isfinite(curve_radius):
                    point.max_v = min(
                        math.sqrt(point.constraints.max_acceleration_mps_sq * math.fabs(curve_radius)),
                        point.constraints.max_velocity_mps,
                    )
                else:
                    point.max_v = point.constraints.max_velocity_mps

                if i != 0:
                    point.distance_along_path = self.get_point(i - 1).distance_along_path + (
                        self.get_point(i - 1).position.distance(point.position)
                    )

            self.get_point(self.num_points() - 1).rotation_target = RotationTarget(-1, self._goal_end_state.rotation)
            self.get_point(self.num_points() - 1).max_v = self._goal_end_state.velocity

    def _get_curve_radius_at_point(self, index: int) -> float:
        """Internal: get curve radius at point."""
        if self.num_points() < 3:
            return float("inf")

        if index == 0:
            return calculate_radius(
                self.get_point(index).position, self.get_point(index + 1).position, self.get_point(index + 2).position
            )
        elif index == self.num_points() - 1:
            return calculate_radius(
                self.get_point(index - 2).position, self.get_point(index - 1).position, self.get_point(index).position
            )
        else:
            return calculate_radius(
                self.get_point(index - 1).position, self.get_point(index).position, self.get_point(index + 1).position
            )
