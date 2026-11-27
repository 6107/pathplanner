from typing import Callable, List, Union
from wpimath import Pose2d
from .path import PathPlannerPath


class PathPlannerLogging:
    """Callbacks for logging the current pose, target pose and active path."""
    _log_current_pose: Callable[[Pose2d], None] = None
    _log_target_pose: Callable[[Pose2d], None] = None
    _log_active_path: Callable[[List[Pose2d]], None] = None

    @staticmethod
    def set_log_current_pose_callback(log_current_pose: Callable[[Pose2d], None]) -> None:
        """
        Set the logging callback for the current robot pose

        :param log_current_pose: Consumer that accepts the current robot pose. Can be null to disable logging this value.
        """
        PathPlannerLogging._log_current_pose = log_current_pose

    @staticmethod
    def set_log_target_pose_callback(log_target_pose: Callable[[Pose2d], None]) -> None:
        """
        Set the logging callback for the target robot pose

        :param log_target_pose: Consumer that accepts the target robot pose. Can be null to disable logging this value.
        """
        PathPlannerLogging._log_target_pose = log_target_pose

    @staticmethod
    def set_log_active_path_callback(log_active_path: Callable[[List[Pose2d]], None]) -> None:
        """
        Set the logging callback for the active path

        :param log_active_path: Consumer that accepts the active path as a list of poses. Can be null to disable logging this value.
        """
        PathPlannerLogging._log_active_path = log_active_path

    @staticmethod
    def log_current_pose(pose: Pose2d) -> None:
        """
        Log the current robot pose. This is used internally.

        :param pose: The current robot pose
        """
        if PathPlannerLogging._log_current_pose is not None:
            PathPlannerLogging._log_current_pose(pose)

    @staticmethod
    def log_target_pose(pose: Pose2d) -> None:
        """
        Log the target robot pose. This is used internally.

        :param pose: The target robot pose
        """
        if PathPlannerLogging._log_target_pose is not None:
            PathPlannerLogging._log_target_pose(pose)

    @staticmethod
    def log_active_path(path: Union[PathPlannerPath, None]) -> None:
        """
        Log the active path. This is used internally.

        :param path: The active path
        """
        if PathPlannerLogging._log_active_path is not None:
            if path is not None:
                PathPlannerLogging._log_active_path(path.get_path_poses())
            else:
                PathPlannerLogging._log_active_path([])
