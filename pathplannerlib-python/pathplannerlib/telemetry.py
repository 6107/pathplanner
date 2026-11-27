from ntcore import DoubleArrayPublisher, NetworkTableInstance, StructArrayPublisher, StructPublisher
from wpimath import Pose2d

from .path import PathPlannerPath


class PPLibTelemetry:
    """Publishes PathPlannerLib telemetry to NetworkTables."""

    _comp_mode: bool = False
    _vel_pub: DoubleArrayPublisher = (
        NetworkTableInstance.get_default().get_double_array_topic("/PathPlanner/vel").publish()
    )
    _pose_pub: StructPublisher = (
        NetworkTableInstance.get_default().get_struct_topic("/PathPlanner/currentPose", Pose2d).publish()
    )
    _path_pub: StructArrayPublisher = (
        NetworkTableInstance.get_default().get_struct_array_topic("/PathPlanner/activePath", Pose2d).publish()
    )
    _target_pose_pub: StructPublisher = (
        NetworkTableInstance.get_default().get_struct_topic("/PathPlanner/targetPose", Pose2d).publish()
    )

    @staticmethod
    def enable_competition_mode() -> None:
        """Reduce telemetry published while in competition."""
        PPLibTelemetry._comp_mode = True

    @staticmethod
    def set_velocities(
        actual_vel: float, commanded_vel: float, actual_ang_vel: float, commanded_ang_vel: float
    ) -> None:
        """
        Publish actual and commanded velocities.

        :param actual_vel: Actual linear velocity (m/s)
        :param commanded_vel: Commanded linear velocity (m/s)
        :param actual_ang_vel: Actual angular velocity (rad/s)
        :param commanded_ang_vel: Commanded angular velocity (rad/s)
        """
        if not PPLibTelemetry._comp_mode:
            PPLibTelemetry._vel_pub.set([actual_vel, commanded_vel, actual_ang_vel, commanded_ang_vel])

    @staticmethod
    def set_current_pose(pose: Pose2d) -> None:
        """
        Publish the current robot pose.

        :param pose: Current pose
        """
        if not PPLibTelemetry._comp_mode:
            PPLibTelemetry._pose_pub.set(pose)

    @staticmethod
    def set_target_pose(pose: Pose2d) -> None:
        """
        Publish the target pose.

        :param pose: Target pose
        """
        if not PPLibTelemetry._comp_mode:
            PPLibTelemetry._target_pose_pub.set(pose)

    @staticmethod
    def set_current_path(path: PathPlannerPath) -> None:
        """
        Publish the path currently being followed.

        :param path: The path
        """
        if not PPLibTelemetry._comp_mode:
            PPLibTelemetry._path_pub.set(path.get_path_poses())
