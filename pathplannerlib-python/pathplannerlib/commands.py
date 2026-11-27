import math
from collections.abc import Callable
from math import hypot

import hal
from commands2 import Command, DeferredCommand, SequentialCommandGroup, Subsystem, cmd
from wpilib import Timer
from wpimath import ChassisVelocities, Pose2d, Rotation2d

from .config import RobotConfig
from .controller import *
from .events import EventScheduler
from .logging import PathPlannerLogging
from .path import GoalEndState, IdealStartingState, PathConstraints, PathPlannerPath
from .pathfinding import Pathfinding
from .telemetry import PPLibTelemetry
from .trajectory import PathPlannerTrajectory
from .util import DriveFeedforwards, FlippingUtil, float_lerp


class FollowPathCommand(Command):
    """Command that follows a PathPlannerPath using a path following controller."""

    _original_path: PathPlannerPath
    _pose_supplier: Callable[[], Pose2d]
    _speeds_supplier: Callable[[], ChassisVelocities]
    _output: Callable[[ChassisVelocities, DriveFeedforwards], None]
    _controller: PathFollowingController
    _robot_config: RobotConfig
    _should_flip_path: Callable[[], bool]

    _event_scheduler: EventScheduler

    _timer: Timer = Timer()

    _path: PathPlannerPath = None
    _trajectory: PathPlannerTrajectory = None

    current_path_name: str = ""

    def __init__(
        self,
        path: PathPlannerPath,
        pose_supplier: Callable[[], Pose2d],
        speeds_supplier: Callable[[], ChassisVelocities],
        output: Callable[[ChassisVelocities, DriveFeedforwards], None],
        controller: PathFollowingController,
        robot_config: RobotConfig,
        should_flip_path: Callable[[], bool],
        *requirements: Subsystem,
    ):
        """
        Construct a base path following command

        :param path: The path to follow
        :param pose_supplier: Function that supplies the current field-relative pose of the robot
        :param speeds_supplier: Function that supplies the current robot-relative chassis speeds
        :param output: Output function that accepts robot-relative ChassisVelocities and feedforwards for
            each drive motor. If using swerve, these feedforwards will be in FL, FR, BL, BR order. If
            using a differential drive, they will be in L, R order.
            <p>NOTE: These feedforwards are assuming unoptimized module states. When you optimize your
            module states, you will need to reverse the feedforwards for modules that have been flipped
        :param controller: Path following controller that will be used to follow the path
        :param robot_config The robot configuration
        :param should_flip_path: Should the path be flipped to the other side of the field? This will maintain a global blue alliance origin.
        :param requirements: Subsystems required by this command, usually just the drive subsystem
        """
        super().__init__()

        self._original_path = path
        self._pose_supplier = pose_supplier
        self._speeds_supplier = speeds_supplier
        self._output = output
        self._controller = controller
        self._robot_config = robot_config
        self._should_flip_path = should_flip_path
        self._event_scheduler = EventScheduler()

        self.add_requirements(*requirements)

        event_reqs = EventScheduler.get_scheduler_requirements(self._original_path)
        for req in requirements:
            if req in event_reqs:
                raise RuntimeError("Events that are triggered during path following cannot require the drive subsystem")
        self.add_requirements(*event_reqs)

        self._path = self._original_path
        # Ensure the ideal trajectory is generated
        ideal_trajectory = self._path.get_ideal_trajectory(self._robot_config)
        if ideal_trajectory is not None:
            self._trajectory = ideal_trajectory

    def initialize(self):
        """Called when the command is scheduled."""
        FollowPathCommand.current_path_name = self._original_path.name
        if self._should_flip_path() and not self._original_path.prevent_flipping:
            self._path = self._original_path.flip_path()
        else:
            self._path = self._original_path

        current_pose = self._pose_supplier()
        current_speeds = self._speeds_supplier()

        self._controller.reset(current_pose, current_speeds)

        linear_vel = math.hypot(current_speeds.vx, current_speeds.vy)

        if self._path.get_ideal_starting_state() is not None:
            # Check if we match the ideal starting state
            ideal_velocity = abs(linear_vel - self._path.get_ideal_starting_state().velocity) <= 0.25
            ideal_rotation = (not self._robot_config.is_holonomic) or abs(
                (current_pose.rotation() - self._path.get_ideal_starting_state().rotation).degrees()
            ) <= 30.0
            if ideal_velocity and ideal_rotation:
                # We can use the ideal trajectory
                self._trajectory = self._path.get_ideal_trajectory(self._robot_config)
            else:
                # We need to regenerate
                self._trajectory = self._path.generate_trajectory(
                    current_speeds, current_pose.rotation(), self._robot_config
                )
        else:
            # No ideal starting state, generate the trajectory
            self._trajectory = self._path.generate_trajectory(
                current_speeds, current_pose.rotation(), self._robot_config
            )

        PathPlannerLogging.log_active_path(self._path)
        PPLibTelemetry.set_current_path(self._path)

        self._event_scheduler.initialize(self._trajectory)

        self._timer.reset()
        self._timer.start()

    def execute(self):
        """Called every loop while the command is scheduled."""
        current_time = self._timer.get()
        target_state = self._trajectory.sample(current_time)
        if not self._controller.is_holonomic() and self._path.is_reversed():
            target_state = target_state.reverse()

        current_pose = self._pose_supplier()
        current_speeds = self._speeds_supplier()

        target_speeds = self._controller.calculate_robot_relative_speeds(current_pose, target_state)

        current_vel = math.hypot(current_speeds.vx, current_speeds.vy)

        PPLibTelemetry.set_current_pose(current_pose)
        PathPlannerLogging.log_current_pose(current_pose)

        PPLibTelemetry.set_target_pose(target_state.pose)
        PathPlannerLogging.log_target_pose(target_state.pose)

        PPLibTelemetry.set_velocities(
            current_vel, target_state.linear_velocity, current_speeds.omega, target_speeds.omega
        )

        self._output(target_speeds, target_state.feedforwards)

        self._event_scheduler.execute(current_time)

    def is_finished(self) -> bool:
        """Return True when the command has completed."""
        total_time = self._trajectory.get_total_time_seconds()
        return self._timer.has_elapsed(total_time) or not math.isfinite(total_time)

    def end(self, interrupted: bool):
        """
        Called when the command ends.

        :param interrupted: True if the command was interrupted
        """
        self._timer.stop()
        FollowPathCommand.current_path_name = ""

        # Only output 0 speeds when ending a path that is supposed to stop, this allows interrupting
        # the command to smoothly transition into some auto-alignment routine
        if not interrupted and self._path.get_goal_end_state().velocity < 0.1:
            self._output(ChassisVelocities(), DriveFeedforwards.zeros(self._robot_config.num_modules))

        PathPlannerLogging.log_active_path(None)

        self._event_scheduler.end()


class PathfindingCommand(Command):
    """Command that pathfinds to a target pose or path start and then drives there."""

    _timer: Timer = Timer()
    _target_path: PathPlannerPath | None
    _target_pose: Pose2d
    _original_target_pose: Pose2d
    _goal_end_state: GoalEndState
    _constraints: PathConstraints
    _pose_supplier: Callable[[], Pose2d]
    _speeds_supplier: Callable[[], ChassisVelocities]
    _output: Callable[[ChassisVelocities, DriveFeedforwards], None]
    _controller: PathFollowingController
    _robot_config: RobotConfig
    _should_flip_path: Callable[[], bool]

    _current_path: PathPlannerPath | None
    _current_trajectory: PathPlannerTrajectory | None

    _time_offset: float = 0

    _finish: bool = False

    _instances: int = 0

    def __init__(
        self,
        constraints: PathConstraints,
        pose_supplier: Callable[[], Pose2d],
        speeds_supplier: Callable[[], ChassisVelocities],
        output: Callable[[ChassisVelocities, DriveFeedforwards], None],
        controller: PathFollowingController,
        robot_config: RobotConfig,
        should_flip_path: Callable[[], bool],
        *requirements: Subsystem,
        target_path: PathPlannerPath = None,
        target_pose: Pose2d = None,
        goal_end_vel: float = 0,
    ):
        """
        Construct a pathfinding command

        :param constraints: The constraints to use while path following
        :param pose_supplier: Function that supplies the current field-relative pose of the robot
        :param speeds_supplier: Function that supplies the current robot-relative chassis speeds
        :param output: Output function that accepts robot-relative ChassisVelocities and feedforwards for
            each drive motor. If using swerve, these feedforwards will be in FL, FR, BL, BR order. If
            using a differential drive, they will be in L, R order.
            <p>NOTE: These feedforwards are assuming unoptimized module states. When you optimize your
            module states, you will need to reverse the feedforwards for modules that have been flipped
        :param controller: Path following controller that will be used to follow the path
        :param robot_config The robot configuration
        :param should_flip_path: Should the path be flipped to the other side of the field? This will maintain a global blue alliance origin.
        :param requirements: Subsystems required by this command, usually just the drive subsystem
        :param target_path: The path to pathfind to. This should be None if target_pose is specified
        :param target_pose: The pose to pathfind to. This should be None if target_path is specified
        :param goal_end_vel: The goal end velocity when reaching the target path/pose
        """
        super().__init__()
        if target_path is None and target_pose is None:
            raise ValueError("Either target_path or target_pose must be specified for PathfindingCommand")

        self.add_requirements(*requirements)

        Pathfinding.ensure_initialized()

        self._constraints = constraints
        self._controller = controller
        self._pose_supplier = pose_supplier
        self._speeds_supplier = speeds_supplier
        self._output = output
        self._robot_config = robot_config
        self._should_flip_path = should_flip_path

        if target_path is not None:
            target_rotation = Rotation2d()
            goal_end_vel = target_path.get_global_constraints().max_velocity_mps
            if target_path.is_choreo_path():
                # Can use ideal trajectory here without issue since all choreo paths have an ideal trajectory
                choreo_traj = target_path.get_ideal_trajectory(self._robot_config)
                target_rotation = choreo_traj.get_initial_state().pose.rotation()
                goal_end_vel = choreo_traj.get_initial_state().linear_velocity
            else:
                for p in target_path.get_all_path_points():
                    if p.rotation_target is not None:
                        target_rotation = p.rotation_target.target
                        break
            self._target_path = target_path
            self._target_pose = Pose2d(target_path.get_point(0).position, target_rotation)
            self._original_target_pose = Pose2d(target_path.get_point(0).position, target_rotation)
            self._goal_end_state = GoalEndState(goal_end_vel, target_rotation)
        else:
            self._target_path = None
            self._target_pose = target_pose
            self._original_target_pose = target_pose
            self._goal_end_state = GoalEndState(goal_end_vel, target_pose.rotation())

        PathfindingCommand._instances += 1
        hal.report_usage("PathPlanner/PathfindingCommand", PathfindingCommand._instances, "")

    def initialize(self):
        """Called when the command is scheduled."""
        self._current_trajectory = None
        self._time_offset = 0.0
        self._finish = False

        current_pose = self._pose_supplier()

        self._controller.reset(current_pose, self._speeds_supplier())

        if self._target_path is not None:
            self._original_target_pose = Pose2d(
                self._target_path.get_point(0).position, self._original_target_pose.rotation()
            )
            if self._should_flip_path():
                self._target_pose = FlippingUtil.flip_field_pose(self._original_target_pose)
                self._goal_end_state = GoalEndState(self._goal_end_state.velocity, self._target_pose.rotation())

        if current_pose.translation().distance(self._target_pose.translation()) < 0.5:
            self._output(ChassisVelocities(), DriveFeedforwards.zeros(self._robot_config.num_modules))
            self._finish = True
        else:
            Pathfinding.set_start_position(current_pose.translation())
            Pathfinding.set_goal_position(self._target_pose.translation())

    def execute(self):
        """Called every loop while the command is scheduled."""
        if self._finish:
            return

        current_pose = self._pose_supplier()
        current_speeds = self._speeds_supplier()

        PathPlannerLogging.log_current_pose(current_pose)
        PPLibTelemetry.set_current_pose(current_pose)

        # Skip new paths if we are close to the end
        skip_updates = (
            self._current_trajectory is not None
            and current_pose.translation().distance(self._current_trajectory.get_end_state().pose.translation()) < 2.0
        )

        if not skip_updates and Pathfinding.is_new_path_available():
            self._current_path = Pathfinding.get_current_path(self._constraints, self._goal_end_state)

            if self._current_path is not None:
                self._current_trajectory = PathPlannerTrajectory(
                    self._current_path, current_speeds, current_pose.rotation(), self._robot_config
                )
                if not math.isfinite(self._current_trajectory.get_total_time_seconds()):
                    self._finish = True
                    return

                # Find the two closest states in front of and behind robot
                closest_state1_idx = 0
                closest_state2_idx = 1
                while closest_state2_idx < len(self._current_trajectory.get_states()) - 1:
                    closest2_dist = (
                        self._current_trajectory.get_state(closest_state2_idx)
                        .pose.translation()
                        .distance(current_pose.translation())
                    )
                    next_dist = (
                        self._current_trajectory.get_state(closest_state2_idx + 1)
                        .pose.translation()
                        .distance(current_pose.translation())
                    )

                    if next_dist < closest2_dist:
                        closest_state1_idx += 1
                        closest_state2_idx += 1
                    else:
                        break

                # Use the closest 2 states to interpolate what the time offset should be
                # This will account for the delay in pathfinding
                closest_state1 = self._current_trajectory.get_state(closest_state1_idx)
                closest_state2 = self._current_trajectory.get_state(closest_state2_idx)

                d = closest_state1.pose.translation().distance(closest_state2.pose.translation())
                t = (current_pose.translation().distance(closest_state1.pose.translation())) / d
                t = min(1.0, max(0.0, t))

                self._time_offset = float_lerp(closest_state1.time_seconds, closest_state2.time_seconds, t)

                # If the robot is stationary and at the start of the path, set the time offset to the
                # next loop
                # This can prevent an issue where the robot will remain stationary if new paths come in
                # every loop

                if self._time_offset <= 0.02 and math.hypot(current_speeds.vx, current_speeds.vy) < 0.1:
                    self._time_offset = 0.02

                PathPlannerLogging.log_active_path(self._current_path)
                PPLibTelemetry.set_current_path(self._current_path)

            self._timer.reset()
            self._timer.start()

        if self._current_trajectory is not None:
            target_state = self._current_trajectory.sample(self._timer.get() + self._time_offset)

            target_speeds = self._controller.calculate_robot_relative_speeds(current_pose, target_state)

            current_vel = math.hypot(current_speeds.vx, current_speeds.vy)

            PPLibTelemetry.set_current_pose(current_pose)
            PathPlannerLogging.log_current_pose(current_pose)

            PPLibTelemetry.set_target_pose(target_state.pose)
            PathPlannerLogging.log_target_pose(target_state.pose)

            PPLibTelemetry.set_velocities(
                current_vel, target_state.linear_velocity, current_speeds.omega, target_speeds.omega
            )

            self._output(target_speeds, target_state.feedforwards)

    def is_finished(self) -> bool:
        """Return True when the command has completed."""
        if self._finish:
            return True

        if self._target_path is not None and not self._target_path.is_choreo_path():
            current_pose = self._pose_supplier()
            current_speeds = self._speeds_supplier()

            current_vel = math.hypot(current_speeds.vx, current_speeds.vy)
            stopping_distance = (current_vel**2) / (2 * self._constraints.max_acceleration_mps_sq)

            return current_pose.translation().distance(self._target_pose.translation()) <= stopping_distance

        if self._current_trajectory is not None:
            return self._timer.has_elapsed(self._current_trajectory.get_total_time_seconds() - self._time_offset)

        return False

    def end(self, interrupted: bool):
        """
        Called when the command ends.

        :param interrupted: True if the command was interrupted
        """
        self._timer.stop()

        # Only output 0 speeds when ending a path that is supposed to stop, this allows interrupting
        # the command to smoothly transition into some auto-alignment routine
        if not interrupted and self._goal_end_state.velocity < 0.1:
            self._output(ChassisVelocities(), DriveFeedforwards.zeros(self._robot_config.num_modules))

        PathPlannerLogging.log_active_path(None)


class PathfindThenFollowPath(SequentialCommandGroup):
    """Command group that pathfinds to the start of a path and then follows it."""

    def __init__(
        self,
        goal_path: PathPlannerPath,
        pathfinding_constraints: PathConstraints,
        pose_supplier: Callable[[], Pose2d],
        speeds_supplier: Callable[[], ChassisVelocities],
        output: Callable[[ChassisVelocities, DriveFeedforwards], None],
        controller: PathFollowingController,
        robot_config: RobotConfig,
        should_flip_path: Callable[[], bool],
        *requirements: Subsystem,
    ):
        """
        Constructs a new PathfindThenFollowPath command group.

        :param goal_path: the goal path to follow
        :param pathfinding_constraints: the path constraints for pathfinding
        :param pose_supplier: a supplier for the robot's current pose
        :param speeds_supplier: a supplier for the robot's current robot relative speeds
        :param output: Output function that accepts robot-relative ChassisVelocities and feedforwards for
            each drive motor. If using swerve, these feedforwards will be in FL, FR, BL, BR order. If
            using a differential drive, they will be in L, R order.
            <p>NOTE: These feedforwards are assuming unoptimized module states. When you optimize your
            module states, you will need to reverse the feedforwards for modules that have been flipped
        :param controller Path following controller that will be used to follow the path
        :param robot_config The robot configuration
        :param should_flip_path: Should the path be flipped to the other side of the field? This will maintain a global blue alliance origin.
        :param requirements: the subsystems required by this command (drive subsystem)
        """
        super().__init__()

        def build_join_command() -> Command:
            """
            Build a command that follows the path and runs the given command in parallel as configured.

            Internal helper for PathfindThenFollowPath.
            """
            if goal_path.num_points() < 2:
                return cmd.none()

            start_pose = pose_supplier()
            start_speeds = speeds_supplier()
            start_field_speeds = start_speeds.to_field_relative(start_pose.rotation())

            start_heading = Rotation2d(start_field_speeds.vx, start_field_speeds.vy)

            end_waypoint = Pose2d(goal_path.get_point(0).position, goal_path.get_initial_heading())
            should_flip = should_flip_path() and not goal_path.prevent_flipping
            if should_flip:
                end_waypoint = FlippingUtil.flip_field_pose(end_waypoint)

            end_state = GoalEndState(pathfinding_constraints.max_velocity_mps, start_pose.rotation())
            if goal_path.get_ideal_starting_state() is not None:
                end_rot = goal_path.get_ideal_starting_state().rotation
                if should_flip:
                    end_rot = FlippingUtil.flip_field_rotation(end_rot)
                end_state = GoalEndState(goal_path.get_ideal_starting_state().velocity, end_rot)

            join_path = PathPlannerPath(
                PathPlannerPath.waypoints_from_poses([Pose2d(start_pose.translation(), start_heading), end_waypoint]),
                pathfinding_constraints,
                IdealStartingState(hypot(start_speeds.vx, start_speeds.vy), start_pose.rotation()),
                end_state,
            )
            join_path.prevent_flipping = True

            return FollowPathCommand(
                join_path,
                pose_supplier,
                speeds_supplier,
                output,
                controller,
                robot_config,
                should_flip_path,
                *requirements,
            )

        self.add_commands(
            PathfindingCommand(
                pathfinding_constraints,
                pose_supplier,
                speeds_supplier,
                output,
                controller,
                robot_config,
                should_flip_path,
                *requirements,
                target_path=goal_path,
            ),
            DeferredCommand(build_join_command, requirements),
            FollowPathCommand(
                goal_path,
                pose_supplier,
                speeds_supplier,
                output,
                controller,
                robot_config,
                should_flip_path,
                *requirements,
            ),
        )
