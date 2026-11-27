import json
import os
from collections.abc import Callable

import hal
from commands2 import cmd
from commands2.button import Trigger
from commands2.command import Command
from commands2.functionalcommand import FunctionalCommand
from commands2.subsystem import Subsystem
from tunables import Selectable
from wpilib import EventLoop, Timer, get_deploy_directory, report_error, report_warning
from wpimath import ChassisVelocities, Pose2d, Translation2d

from .commands import FollowPathCommand, PathfindingCommand, PathfindThenFollowPath
from .config import RobotConfig
from .controller import PathFollowingController
from .events import EventTrigger, PointTowardsZoneTrigger
from .path import PathConstraints, PathPlannerPath
from .util import DriveFeedforwards, FlippingUtil


class NamedCommands:
    """Registry of named commands that can be referenced from PathPlanner paths and autos."""

    _named_commands: dict = {}

    @staticmethod
    def register_command(name: str, command: Command) -> None:
        """
        Registers a command with the given name

        :param name: the name of the command
        :param command: the command to register
        """
        NamedCommands._named_commands[name] = command

    @staticmethod
    def has_command(name: str) -> bool:
        """
        Returns whether a command with the given name has been registered.

        :param name: the name of the command to check
        :return: true if a command with the given name has been registered, false otherwise
        """
        return name in NamedCommands._named_commands

    @staticmethod
    def get_command(name: str) -> Command:
        """
        Returns the command with the given name.

        :param name: the name of the command to get
        :return: the command with the given name, wrapped in a functional command, or a none command if it has not been registered
        """
        if NamedCommands.has_command(name):
            return CommandUtil.wrapped_event_command(NamedCommands._named_commands[name])
        else:
            report_warning(
                f"PathPlanner attempted to create a command '{name}' that has not been registered with NamedCommands.registerCommand",
                False,
            )
            return cmd.none()


class CommandUtil:
    """Utilities for building commands from PathPlanner auto/path JSON."""

    @staticmethod
    def wrapped_event_command(event_command: Command) -> Command:
        """
        Wraps a command with a functional command that calls the command's initialize, execute, end,
        and is_finished methods. This allows a command in the event map to be reused multiple times in
        different command groups

        :param event_command: the command to wrap
        :return: a functional command that wraps the given command
        """
        return FunctionalCommand(
            lambda: event_command.initialize(),
            lambda: event_command.execute(),
            lambda interupted: event_command.end(interupted),
            lambda: event_command.is_finished(),
            *event_command.get_requirements(),
        )

    @staticmethod
    def command_from_json(command_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """
        Builds a command from the given json object

        :param command_json: the json dict to build the command from
        :param load_choreo_paths: Load path commands using choreo trajectories
        :param mirror: Should the paths be mirrored
        :return: a command built from the json dict
        """
        cmd_type = str(command_json["type"])
        data = command_json["data"]

        if cmd_type == "wait":
            return CommandUtil._wait_command_from_data(data)
        elif cmd_type == "named":
            return CommandUtil._named_command_from_data(data)
        elif cmd_type == "path":
            return CommandUtil._path_command_from_data(data, load_choreo_paths, mirror)
        elif cmd_type == "sequential":
            return CommandUtil._sequential_group_from_data(data, load_choreo_paths, mirror)
        elif cmd_type == "parallel":
            return CommandUtil._parallel_group_from_data(data, load_choreo_paths, mirror)
        elif cmd_type == "race":
            return CommandUtil._race_group_from_data(data, load_choreo_paths, mirror)
        elif cmd_type == "deadline":
            return CommandUtil._deadline_group_from_data(data, load_choreo_paths, mirror)

        return cmd.none()

    @staticmethod
    def _wait_command_from_data(data_json: dict) -> Command:
        """Internal: wait command from data."""
        wait_json = data_json["waitTime"]
        if wait_json is dict:
            # Choreo expression
            return cmd.wait_seconds(float(wait_json["val"]))
        else:
            return cmd.wait_seconds(float(wait_json))

    @staticmethod
    def _named_command_from_data(data_json: dict) -> Command:
        """Internal: named command from data."""
        name = str(data_json["name"])
        return NamedCommands.get_command(name)

    @staticmethod
    def _path_command_from_data(data_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """Internal: path command from data."""
        path_name = str(data_json["pathName"])

        path = (
            PathPlannerPath.from_choreo_trajectory(path_name)
            if load_choreo_paths
            else PathPlannerPath.from_path_file(path_name)
        )
        if mirror:
            path = path.mirror_path()
        return AutoBuilder.follow_path(path)

    @staticmethod
    def _sequential_group_from_data(data_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """Internal: sequential group from data."""
        commands = [
            CommandUtil.command_from_json(cmd_json, load_choreo_paths, mirror) for cmd_json in data_json["commands"]
        ]
        return cmd.sequence(*commands)

    @staticmethod
    def _parallel_group_from_data(data_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """Internal: parallel group from data."""
        commands = [
            CommandUtil.command_from_json(cmd_json, load_choreo_paths, mirror) for cmd_json in data_json["commands"]
        ]
        return cmd.parallel(*commands)

    @staticmethod
    def _race_group_from_data(data_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """Internal: race group from data."""
        commands = [
            CommandUtil.command_from_json(cmd_json, load_choreo_paths, mirror) for cmd_json in data_json["commands"]
        ]
        return cmd.race(*commands)

    @staticmethod
    def _deadline_group_from_data(data_json: dict, load_choreo_paths: bool, mirror: bool) -> Command:
        """Internal: deadline group from data."""
        commands = [
            CommandUtil.command_from_json(cmd_json, load_choreo_paths, mirror) for cmd_json in data_json["commands"]
        ]
        return cmd.deadline(*commands)


class PathPlannerAuto(Command):
    """Command that runs an auto created in the PathPlanner GUI, including its event triggers."""

    _auto_command: Command
    _starting_pose: Pose2d

    _auto_loop: EventLoop
    _timer: Timer
    _is_running: bool = False

    _instances: int = 0

    def __init__(self, auto_name: str, mirror: bool = False):
        """
        Constructs a new PathPlannerAuto command.

        :param auto_name: the name of the autonomous routine to load and run
        :param mirror: Mirror all paths to the other side of the current alliance. For example, if a
            path is on the right of the blue alliance side of the field, it will be mirrored to the
            left of the blue alliance side of the field.
        """
        super().__init__()

        if not AutoBuilder.is_configured():
            raise RuntimeError("AutoBuilder was not configured before attempting to load a PathPlannerAuto from file")

        file_path = os.path.join(get_deploy_directory(), "pathplanner", "autos", auto_name + ".auto")

        with open(file_path, "r") as f:
            auto_json = json.loads(f.read())

            version = str(auto_json["version"])
            versions = version.split(".")

            if versions[0] != "2025":
                raise RuntimeError(
                    "Incompatible file version for '"
                    + auto_name
                    + ".auto'. Actual: '"
                    + version
                    + "' Expected: '2025.X'"
                )

            self._init_from_json(auto_json, mirror)

        self.add_requirements(*self._auto_command.get_requirements())
        self.set_name(auto_name)

        self._auto_loop = EventLoop()
        self.timer = Timer()

        PathPlannerAuto._instances += 1
        hal.report_usage("PathPlanner/PathPlannerAuto", PathPlannerAuto._instances, "")

    def _init_from_json(self, auto_json: dict, mirror: bool):
        """Internal: init from json."""
        command_json = auto_json["command"]
        choreo_auto = "choreoAuto" in auto_json and bool(auto_json["choreoAuto"])
        command = CommandUtil.command_from_json(command_json, choreo_auto, mirror)
        reset_odom = "resetOdom" in auto_json and bool(auto_json["resetOdom"])
        paths_in_auto = PathPlannerAuto._paths_from_command_json(command_json, choreo_auto)
        if len(paths_in_auto) > 0:
            path0 = paths_in_auto[0]
            if mirror:
                path0 = path0.mirror_path()
            if AutoBuilder.is_holonomic():
                self._starting_pose = Pose2d(path0.get_point(0).position, path0.get_ideal_starting_state().rotation)
            else:
                self._starting_pose = path0.get_starting_differential_pose()
        else:
            self._starting_pose = Pose2d()

        if reset_odom:
            self._auto_command = cmd.sequence(AutoBuilder.reset_odom(self._starting_pose), command)
        else:
            self._auto_command = command

    @staticmethod
    def _paths_from_command_json(command_json: dict, choreo_paths: bool) -> list[PathPlannerPath]:
        """Internal: paths from command json."""
        paths = []

        cmd_type = str(command_json["type"])
        data = command_json["data"]

        if cmd_type == "path":
            path_name = str(data["pathName"])
            if choreo_paths:
                paths.append(PathPlannerPath.from_choreo_trajectory(path_name))
            else:
                paths.append(PathPlannerPath.from_path_file(path_name))
        elif cmd_type == "sequential" or cmd_type == "parallel" or cmd_type == "race" or cmd_type == "deadline":
            for cmd_json in data["commands"]:
                paths.extend(PathPlannerAuto._paths_from_command_json(cmd_json, choreo_paths))
        return paths

    @staticmethod
    def get_path_group_from_auto_file(auto_name: str) -> list[PathPlannerPath]:
        """
        Get a list of every path in the given auto (depth first)

        :param auto_name: Name of the auto to get the path group from
        :return: List of paths in the auto
        """
        file_path = os.path.join(get_deploy_directory(), "pathplanner", "autos", auto_name + ".auto")

        with open(file_path, "r") as f:
            auto_json = json.loads(f.read())
            choreo_auto = "choreoAuto" in auto_json and bool(auto_json["choreoAuto"])

            return PathPlannerAuto._paths_from_command_json(auto_json["command"], choreo_auto)

    def initialize(self):
        """Called when the command is scheduled."""
        self._auto_command.initialize()
        self.timer.restart()

        self._is_running = True
        self._auto_loop.poll()

    def execute(self):
        """Called every loop while the command is scheduled."""
        self._auto_command.execute()

        self._auto_loop.poll()

    def is_finished(self) -> bool:
        """Return True when the command has completed."""
        return self._auto_command.is_finished()

    def end(self, interrupted: bool):
        """
        Called when the command ends.

        :param interrupted: True if the command was interrupted
        """
        self._auto_command.end(interrupted)
        self.timer.stop()

        self._is_running = False
        self._auto_loop.poll()

    def condition(self, condition: Callable[[], bool]) -> Trigger:
        """
        Create a trigger with a custom condition. This will be polled by this auto's event loop so that
        its condition is only polled when this auto is running.

        :param condition: The condition represented by this trigger
        :return: Custom condition trigger
        """
        return Trigger(self._auto_loop, condition)

    def is_running(self) -> Trigger:
        """
        Create a trigger that is high when this auto is running, and low when it is not running

        :return: is_running trigger
        """
        return self.condition(lambda: self._is_running)

    def time_elapsed(self, time: float) -> Trigger:
        """
        Trigger that is high when the given time has elapsed

        :param time: The amount of time this auto should run before the trigger is activated
        :return: time_elapsed trigger
        """
        return self.condition(lambda: self.timer.time_elapsed(time))

    def time_range(self, start_time: float, end_time: float) -> Trigger:
        """
        Trigger that is high when within a range of time since the start of this auto

        :param start_time: The starting time of the range
        :param end_time: The ending time of the range
        :return: time_range trigger
        """
        return self.condition(lambda: start_time <= self.timer.get() <= end_time)

    def event(self, event_name: str) -> Trigger:
        """
        Create an EventTrigger that will be polled by this auto instead of globally across all path
        following commands

        :param event_name: The event name that controls this trigger
        :return: EventTrigger for this auto
        """
        return EventTrigger(event_name, self._auto_loop)

    def point_towards_zone(self, zone_name: str) -> Trigger:
        """
        Create a PointTowardsZoneTrigger that will be polled by this auto instead of globally across
        all path following commands

        :param zone_name: The point towards zone name that controls this trigger
        :return: PointTowardsZoneTrigger for this auto
        """
        return PointTowardsZoneTrigger(zone_name, self._auto_loop)

    def active_path(self, path_name: str) -> Trigger:
        """
        Create a trigger that is high when a certain path is being followed

        :param path_name: The name of the path to check for
        :return: active_path trigger
        """
        return self.condition(lambda: path_name == FollowPathCommand.current_path_name)

    def near_field_position(self, field_position: Translation2d, tolerance_meters: float) -> Trigger:
        """
        Create a trigger that is high when near a given field position. This field position is not
        automatically flipped

        :param field_position: The target field position
        :param tolerance_meters: The position tolerance, in meters. The trigger will be high when within this distance from the target position
        :return: near_field_position trigger
        """
        return self.condition(
            lambda: AutoBuilder.get_current_pose().translation().distance(field_position) <= tolerance_meters
        )

    def near_field_position_auto_flipped(self, blue_field_position: Translation2d, tolerance_meters: float) -> Trigger:
        """
        Create a trigger that is high when near a given field position. This field position will be
        automatically flipped

        :param blue_field_position: The target field position if on the blue alliance
        :param tolerance_meters: The position tolerance, in meters. The trigger will be high when within
            this distance from the target position
        :return: near_field_position_auto_flipped trigger
        """
        red_field_position = FlippingUtil.flip_field_position(blue_field_position)

        def near_field_pos_flipped_condition() -> bool:
            """Condition true when near a field position, flipped for the red alliance."""
            if AutoBuilder.should_flip():
                return AutoBuilder.get_current_pose().translation().distance(red_field_position) <= tolerance_meters
            else:
                return AutoBuilder.get_current_pose().translation().distance(blue_field_position) <= tolerance_meters

        return self.condition(near_field_pos_flipped_condition)

    def in_field_area(self, bounding_box_min: Translation2d, bounding_box_max: Translation2d) -> Trigger:
        """
        Create a trigger that will be high when the robot is within a given area on the field. These
        positions will not be automatically flipped

        :param bounding_box_min: The minimum position of the bounding box for the target field area. The X
            and Y coordinates of this position should be less than the max position.
        :param bounding_box_max: The maximum position of the bounding box for the target field area. The X
            and Y coordinates of this position should be greater than the min position.
        :return: in_field_area trigger
        """
        if bounding_box_min.x >= bounding_box_max.x or bounding_box_min.y >= bounding_box_max.y:
            raise ValueError(
                "Minimum bounding box position must have X and Y coordinates less than the maximum bounding box position"
            )

        def in_field_area_condition() -> bool:
            """Condition true when inside a field area."""
            current_pose = AutoBuilder.get_current_pose()
            return (
                bounding_box_min.x >= current_pose.x <= bounding_box_max.x
                and bounding_box_min.y >= current_pose.y <= bounding_box_max.y
            )

        return self.condition(in_field_area_condition)

    def in_field_area_auto_flipped(
        self, blue_bounding_box_min: Translation2d, blue_bounding_box_max: Translation2d
    ) -> Trigger:
        """
        Create a trigger that will be high when the robot is within a given area on the field. These
        positions will be automatically flipped

        :param blue_bounding_box_min: The minimum position of the bounding box for the target field area if
             on the blue alliance. The X and Y coordinates of this position should be less than the max
             position.
        :param blue_bounding_box_max: The maximum position of the bounding box for the target field area if
            on the blue alliance. The X & Y coordinates of this position should be greater than the min
            position.
        :return: in_field_area_auto_flipped trigger
        """
        if blue_bounding_box_min.x >= blue_bounding_box_max.x or blue_bounding_box_min.y >= blue_bounding_box_max.y:
            raise ValueError(
                "Minimum bounding box position must have X and Y coordinates less than the maximum bounding box position"
            )

        red_bounding_box_min = FlippingUtil.flip_field_position(blue_bounding_box_min)
        red_bounding_box_max = FlippingUtil.flip_field_position(blue_bounding_box_max)

        def in_field_area_flipped_condition() -> bool:
            """Condition true when inside a field area, flipped for the red alliance."""
            current_pose = AutoBuilder.get_current_pose()
            if AutoBuilder.should_flip():
                return (
                    red_bounding_box_min.x >= current_pose.x <= red_bounding_box_max.x
                    and red_bounding_box_min.y >= current_pose.y <= red_bounding_box_max.y
                )
            else:
                return (
                    blue_bounding_box_min.x >= current_pose.x <= blue_bounding_box_max.x
                    and blue_bounding_box_min.y >= current_pose.y <= blue_bounding_box_max.y
                )

        return self.condition(in_field_area_flipped_condition)


class AutoBuilder:
    """Static helpers for configuring and building path following and pathfinding commands."""

    _configured: bool = False

    _path_following_command_builder: Callable[[PathPlannerPath], Command] = None
    _get_pose: Callable[[], Pose2d] = None
    _reset_pose: Callable[[Pose2d], None] = None
    _should_flip_path: Callable[[], bool] = None
    _is_holonomic: bool = False

    _pathfinding_configured: bool = False
    _pathfind_to_pose_command_builder: Callable[[Pose2d, PathConstraints, float], Command] = None
    _pathfind_then_follow_path_command_builder: Callable[[PathPlannerPath, PathConstraints], Command] = None

    @staticmethod
    def configure(
        pose_supplier: Callable[[], Pose2d],
        reset_pose: Callable[[Pose2d], None],
        robot_relative_speeds_supplier: Callable[[], ChassisVelocities],
        output: Callable[[ChassisVelocities, DriveFeedforwards], None],
        controller: PathFollowingController,
        robot_config: RobotConfig,
        should_flip_path: Callable[[], bool],
        drive_subsystem: Subsystem,
    ) -> None:
        """
        Configures the AutoBuilder for using PathPlanner's built-in commands.

        :param pose_supplier: a supplier for the robot's current pose
        :param reset_pose: a consumer for resetting the robot's pose
        :param robot_relative_speeds_supplier: a supplier for the robot's current robot relative chassis speeds
        :param output: Output function that accepts robot-relative ChassisVelocities and feedforwards for
            each drive motor. If using swerve, these feedforwards will be in FL, FR, BL, BR order. If
            using a differential drive, they will be in L, R order.
            <p>NOTE: These feedforwards are assuming unoptimized module states. When you optimize your
            module states, you will need to reverse the feedforwards for modules that have been flipped
        :param controller Path following controller that will be used to follow paths
        :param robot_config The robot configuration
        :param should_flip_path: Supplier that determines if paths should be flipped to the other side of the field. This will maintain a global blue alliance origin.
        :param drive_subsystem: the subsystem for the robot's drive
        """
        if AutoBuilder._configured:
            report_error("AutoBuilder has already been configured. This is likely in error.", True)

        AutoBuilder._path_following_command_builder = lambda path: FollowPathCommand(
            path,
            pose_supplier,
            robot_relative_speeds_supplier,
            output,
            controller,
            robot_config,
            should_flip_path,
            drive_subsystem,
        )
        AutoBuilder._get_pose = pose_supplier
        AutoBuilder._reset_pose = reset_pose
        AutoBuilder._configured = True
        AutoBuilder._should_flip_path = should_flip_path
        AutoBuilder._is_holonomic = robot_config.is_holonomic

        AutoBuilder._pathfind_to_pose_command_builder = lambda pose, constraints, goal_end_vel: PathfindingCommand(
            constraints,
            pose_supplier,
            robot_relative_speeds_supplier,
            output,
            controller,
            robot_config,
            lambda: False,
            drive_subsystem,
            target_pose=pose,
            goal_end_vel=goal_end_vel,
        )
        AutoBuilder._pathfind_then_follow_path_command_builder = lambda path, constraints: PathfindThenFollowPath(
            path,
            constraints,
            pose_supplier,
            robot_relative_speeds_supplier,
            output,
            controller,
            robot_config,
            should_flip_path,
            drive_subsystem,
        )
        AutoBuilder._pathfinding_configured = True

    @staticmethod
    def configure_custom(
        path_following_command_builder: Callable[[PathPlannerPath], Command],
        reset_pose: Callable[[Pose2d], None],
        is_holonomic: bool,
        should_flip_pose: Callable[[], bool] = lambda: False,
    ) -> None:
        """
        Configures the AutoBuilder with custom path following command builder. Building pathfinding commands is not supported if using a custom command builder.

        :param path_following_command_builder: a function that builds a command to follow a given path
        :param reset_pose: a consumer for resetting the robot's pose
        :param is_holonomic Does the robot have a holonomic drivetrain
        :param should_flip_pose: Supplier that determines if the starting pose should be flipped to the other side of the field. This will maintain a global blue alliance origin. NOTE: paths will not be flipped when configured with a custom path following command. Flipping the paths must be handled in your command.
        """
        if AutoBuilder._configured:
            report_error("AutoBuilder has already been configured. This is likely in error.", True)

        AutoBuilder._path_following_command_builder = path_following_command_builder
        AutoBuilder._reset_pose = reset_pose
        AutoBuilder._configured = True
        AutoBuilder._should_flip_path = should_flip_pose
        AutoBuilder._is_holonomic = is_holonomic

        AutoBuilder._pathfinding_configured = False

    @staticmethod
    def is_configured() -> bool:
        """
        Returns whether the AutoBuilder has been configured.

        :return: true if the AutoBuilder has been configured, false otherwise
        """
        return AutoBuilder._configured

    @staticmethod
    def is_pathfinding_configured() -> bool:
        """
        Returns whether the AutoBuilder has been configured for pathfinding.

        :return: true if the AutoBuilder has been configured for pathfinding, false otherwise
        """
        return AutoBuilder._pathfinding_configured

    @staticmethod
    def is_holonomic() -> bool:
        """
        Get if AutoBuilder was configured for a holonomic drive train

        :return: True if holonomic
        """
        return AutoBuilder._is_holonomic

    @staticmethod
    def get_current_pose() -> Pose2d:
        """
        Get the current robot pose

        :return: Current robot pose
        """
        return AutoBuilder._get_pose()

    @staticmethod
    def should_flip() -> bool:
        """
        Get if a path or field position should currently be flipped

        :return: True if path/positions should be flipped
        """
        return AutoBuilder._should_flip_path()

    @staticmethod
    def follow_path(path: PathPlannerPath) -> Command:
        """
        Builds a command to follow a path with event markers.

        :param path: the path to follow
        :return: a path following command with events for the given path
        """
        if not AutoBuilder.is_configured():
            raise RuntimeError("Auto builder was used to build a path following command before being configured")

        return AutoBuilder._path_following_command_builder(path)

    @staticmethod
    def pathfind_to_pose(pose: Pose2d, constraints: PathConstraints, goal_end_vel: float = 0.0) -> Command:
        """
        Build a command to pathfind to a given pose. If not using a holonomic drivetrain, the pose rotation and
        rotation delay distance will have no effect.

        :param pose: The pose to pathfind to
        :param constraints: The constraints to use while pathfinding
        :param goal_end_vel: The goal end velocity of the robot when reaching the target pose
        :return: A command to pathfind to a given pose
        """
        if not AutoBuilder.is_pathfinding_configured():
            raise RuntimeError("Auto builder was used to build a pathfinding command before being configured")

        return AutoBuilder._pathfind_to_pose_command_builder(pose, constraints, goal_end_vel)

    @staticmethod
    def pathfind_to_pose_flipped(pose: Pose2d, constraints: PathConstraints, goal_end_vel: float = 0.0) -> Command:
        """
        Build a command to pathfind to a given pose that will be flipped based on the value of the path flipping
        supplier when this command is run. If not using a holonomic drivetrain, the pose rotation and rotation delay
        distance will have no effect.

        :param pose: The pose to pathfind to. This will be flipped if the path flipping supplier returns true
        :param constraints: The constraints to use while pathfinding
        :param goal_end_vel: The goal end velocity of the robot when reaching the target pose
        :return: A command to pathfind to a given pose
        """
        return cmd.either(
            AutoBuilder.pathfind_to_pose(FlippingUtil.flip_field_pose(pose), constraints, goal_end_vel),
            AutoBuilder.pathfind_to_pose(pose, constraints, goal_end_vel),
            AutoBuilder._should_flip_path,
        )

    @staticmethod
    def pathfind_then_follow_path(goal_path: PathPlannerPath, pathfinding_constraints: PathConstraints) -> Command:
        """
        Build a command to pathfind to a given path, then follow that path. If not using a holonomic drivetrain, the pose rotation delay distance will have no effect.

        :param goal_path: The path to pathfind to, then follow
        :param pathfinding_constraints: The constraints to use while pathfinding
        :return: A command to pathfind to a given path, then follow the path
        """
        if not AutoBuilder.is_pathfinding_configured():
            raise RuntimeError("Auto builder was used to build a pathfinding command before being configured")

        return AutoBuilder._pathfind_then_follow_path_command_builder(goal_path, pathfinding_constraints)

    @staticmethod
    def reset_odom(blue_pose: Pose2d) -> Command:
        """
        Create a command to reset the robot's odometry to a given blue alliance pose

        :param blue_pose: The pose to reset to, relative to blue alliance origin
        :return: Command to reset the robot's odometry
        """
        return cmd.run_once(
            lambda: AutoBuilder._reset_pose(
                FlippingUtil.flip_field_pose(blue_pose) if AutoBuilder._should_flip_path() else blue_pose
            )
        )

    @staticmethod
    def build_auto(auto_name: str) -> Command:
        """
        Builds an auto command for the given auto name.

        :param auto_name: the name of the auto to build
        :return: an auto command for the given auto name
        """
        return PathPlannerAuto(auto_name)

    @staticmethod
    def build_auto_chooser(default_auto_name: str = "") -> Selectable:
        """
        Create and populate a sendable chooser with all PathPlannerAutos in the project and the default auto name selected.

        :param default_auto_name: the name of the default auto to be selected in the chooser
        :return: a sendable chooser object populated with all of PathPlannerAutos in the project
        """
        if not AutoBuilder.is_configured():
            raise RuntimeError("AutoBuilder was not configured before attempting to build an auto chooser")
        auto_folder_path = os.path.join(get_deploy_directory(), "pathplanner", "autos")
        auto_list = os.listdir(auto_folder_path)

        chooser = Selectable()
        default_auto_added = False

        for auto in auto_list:
            auto = auto.removesuffix(".auto")
            if auto == default_auto_name:
                default_auto_added = True
                chooser.add_default(auto, AutoBuilder.build_auto(auto))
            else:
                chooser.add(auto, AutoBuilder.build_auto(auto))
        if not default_auto_added:
            chooser.add_default("None", cmd.none())
        else:
            chooser.add("None", cmd.none())
        return chooser
