from wpimath import Pose2d, Translation2d, Rotation2d
from wpimath import ChassisVelocities
from wpimath import PIDController, LTVUnicycleController
from .trajectory import PathPlannerTrajectoryState
from typing import Callable, Union
from .config import PIDConstants
import math


class PathFollowingController:
    def calculate_robot_relative_speeds(self, current_pose: Pose2d,
                                     target_state: PathPlannerTrajectoryState) -> ChassisVelocities:
        """
        Calculates the next output of the path following controller

        :param current_pose: The current robot pose
        :param target_state: The desired trajectory state
        :return: The next robot relative output of the path following controller
        """
        raise NotImplementedError

    def reset(self, current_pose: Pose2d, current_speeds: ChassisVelocities) -> None:
        """
        Resets the controller based on the current state of the robot

        :param current_pose: Current robot pose
        :param current_speeds: Current robot relative chassis speeds
        """
        raise NotImplementedError

    def get_positional_error(self) -> float:
        """
        Get the current positional error between the robot's actual and target positions

        :return: Positional error, in meters
        """
        raise NotImplementedError

    def is_holonomic(self) -> bool:
        """
        Is this controller for holonomic drivetrains? Used to handle some differences in functionality in the path following command.

        :return: True if this controller is for a holonomic drive train
        """
        raise NotImplementedError


class PPHolonomicDriveController(PathFollowingController):
    _x_controller: PIDController
    _y_controller: PIDController
    _rotation_controller: PIDController

    _translation_error: Translation2d
    _is_enabled: bool = True

    _rotation_target_override: Union[Callable[[], Union[Rotation2d, None]], None] = None
    _x_feedback_override: Union[Callable[[], float], None] = None
    _y_feedback_override: Union[Callable[[], float], None] = None
    _rotation_feedback_override: Union[Callable[[], float], None] = None

    def __init__(self, translation_constants: PIDConstants, rotation_constants: PIDConstants, period: float = 0.02):
        """
        Constructs a HolonomicDriveController

        :param translation_constants: PID constants for the translation PID controllers
        :param rotation_constants: PID constants for the rotation controller
        :param period: Period of the control loop in seconds
        """
        self._x_controller = PIDController(translation_constants.kP, translation_constants.kI, translation_constants.kD,
                                          period)
        self._x_controller.set_integrator_range(-translation_constants.i_zone, translation_constants.i_zone)

        self._y_controller = PIDController(translation_constants.kP, translation_constants.kI, translation_constants.kD,
                                          period)
        self._y_controller.set_integrator_range(-translation_constants.i_zone, translation_constants.i_zone)

        # Temp rate limit of 0, will be changed in calculate
        self._rotation_controller = PIDController(rotation_constants.kP, rotation_constants.kI, rotation_constants.kD,
                                                 period)
        self._rotation_controller.set_integrator_range(-rotation_constants.i_zone, rotation_constants.i_zone)
        self._rotation_controller.enable_continuous_input(-math.pi, math.pi)

    def set_enabled(self, enabled: bool) -> None:
        """
        Enables and disables the controller for troubleshooting. When calculate() is called on a disabled controller, only feedforward values are returned.

        :param enabled: If the controller is enabled or not
        """
        self._is_enabled = enabled

    def calculate_robot_relative_speeds(self, current_pose: Pose2d,
                                     target_state: PathPlannerTrajectoryState) -> ChassisVelocities:
        """
        Calculates the next output of the path following controller

        :param current_pose: The current robot pose
        :param target_state: The desired trajectory state
        :return: The next robot relative output of the path following controller
        """
        x_ff = target_state.field_speeds.vx
        y_ff = target_state.field_speeds.vy

        self._translation_error = current_pose.translation() - target_state.pose.translation()

        if not self._is_enabled:
            return ChassisVelocities(x_ff, y_ff, 0).to_robot_relative(current_pose.rotation())

        x_feedback = self._x_controller.calculate(current_pose.x, target_state.pose.x)
        y_feedback = self._y_controller.calculate(current_pose.y, target_state.pose.y)

        target_rotation = target_state.pose.rotation()
        if PPHolonomicDriveController._rotation_target_override is not None:
            rot = PPHolonomicDriveController._rotation_target_override()
            if rot is not None:
                target_rotation = rot

        rotation_feedback = self._rotation_controller.calculate(
            current_pose.rotation().radians(),
            target_rotation.radians()
        )
        rotation_ff = target_state.field_speeds.omega

        if PPHolonomicDriveController._x_feedback_override is not None:
            x_feedback = PPHolonomicDriveController._x_feedback_override()
        if PPHolonomicDriveController._y_feedback_override is not None:
            y_feedback = PPHolonomicDriveController._y_feedback_override()
        if PPHolonomicDriveController._rotation_feedback_override is not None:
            rotation_feedback = PPHolonomicDriveController._rotation_feedback_override()

        return ChassisVelocities(x_ff + x_feedback, y_ff + y_feedback, rotation_ff + rotation_feedback).to_robot_relative(current_pose.rotation())

    def reset(self, current_pose: Pose2d, current_speeds: ChassisVelocities) -> None:
        """
        Resets the controller based on the current state of the robot

        :param current_pose: Current robot pose
        :param current_speeds: Current robot relative chassis speeds
        """
        self._x_controller.reset()
        self._y_controller.reset()
        self._rotation_controller.reset()

    def get_positional_error(self) -> float:
        """
        Get the current positional error between the robot's actual and target positions

        :return: Positional error, in meters
        """
        return self._translation_error.norm()

    def is_holonomic(self) -> bool:
        """
        Is this controller for holonomic drivetrains? Used to handle some differences in functionality in the path following command.

        :return: True if this controller is for a holonomic drive train
        """
        return True

    @staticmethod
    def set_rotation_target_override(rotation_target_override: Union[Callable[[], Union[Rotation2d, None]], None]) -> None:
        """
        Set a supplier that will be used to override the rotation target when path following.

        Use override_rotation_feedback instead, with the output of your own PID controller

        :param rotation_target_override: Supplier to override rotation targets
        """
        PPHolonomicDriveController._rotation_target_override = rotation_target_override

    @staticmethod
    def override_x_feedback(x_feedback_override: Callable[[], float]) -> None:
        """
        Begin overriding the X axis feedback.

        :param x_feedback_override: Callable that returns the desired FIELD-RELATIVE X feedback in meters/sec
        """
        PPHolonomicDriveController._x_feedback_override = x_feedback_override

    @staticmethod
    def clear_x_feedback_override() -> None:
        """
        Stop overriding the X axis feedback, and return to calculating it based on path following error.
        """
        PPHolonomicDriveController._x_feedback_override = None

    @staticmethod
    def override_y_feedback(y_feedback_override: Callable[[], float]) -> None:
        """
        Begin overriding the Y axis feedback.

        :param y_feedback_override: Callable that returns the desired FIELD-RELATIVE Y feedback in meters/sec
        """
        PPHolonomicDriveController._y_feedback_override = y_feedback_override

    @staticmethod
    def clear_y_feedback_override() -> None:
        """
        Stop overriding the Y axis feedback, and return to calculating it based on path following error.
        """
        PPHolonomicDriveController._y_feedback_override = None

    @staticmethod
    def override_xy_feedback(x_feedback_override: Callable[[], float], y_feedback_override: Callable[[], float]) -> None:
        """
        Begin overriding the X and Y axis feedback.

        :param x_feedback_override: Callable that returns the desired FIELD-RELATIVE X feedback in meters/sec
        :param y_feedback_override: Callable that returns the desired FIELD-RELATIVE Y feedback in meters/sec
        """
        PPHolonomicDriveController._x_feedback_override = x_feedback_override
        PPHolonomicDriveController._y_feedback_override = y_feedback_override

    @staticmethod
    def clear_xy_feedback_override() -> None:
        """
        Stop overriding the X and Y axis feedback, and return to calculating it based on path following error.
        """
        PPHolonomicDriveController._x_feedback_override = None
        PPHolonomicDriveController._y_feedback_override = None

    @staticmethod
    def override_rotation_feedback(rotation_feedback_override: Callable[[], float]) -> None:
        """
        Begin overriding the rotation feedback.

        :param rotation_feedback_override: Callable that returns the desired rotation feedback in radians/sec
        """
        PPHolonomicDriveController._rotation_feedback_override = rotation_feedback_override

    @staticmethod
    def clear_rotation_feedback_override() -> None:
        """
        Stop overriding the rotation feedback, and return to calculating it based on path following error.
        """
        PPHolonomicDriveController._rotation_feedback_override = None

    @staticmethod
    def clear_feedback_overrides() -> None:
        """
        Clear all feedback overrides and return to purely using path following error for feedback
        """
        PPHolonomicDriveController._x_feedback_override = None
        PPHolonomicDriveController._y_feedback_override = None
        PPHolonomicDriveController._rotation_feedback_override = None


class PPLTVController(PathFollowingController, LTVUnicycleController):
    _last_error: float = 0.0

    def __init__(self, *args, **kwargs):
        """
        __init__(*args, **kwargs)
        Overloaded function.

        1. __init__(self, dt: wpimath.units.seconds, maxVelocity: wpimath.units.meters_per_second = 9.0) -> None

        Constructs a linear time-varying unicycle controller with default maximum
        desired error tolerances of (0.0625 m, 0.125 m, 2 rad) and default maximum
        desired control effort of (1 m/s, 2 rad/s).

        :param dt:          Discretization timestep.
        :param maxVelocity: The maximum velocity for the controller gain lookup
                            table.
                            @throws std::domain_error if maxVelocity &lt;= 0.

        2. __init__(self, Qelems: Tuple[float, float, float], Relems: Tuple[float, float], dt: wpimath.units.seconds, maxVelocity: wpimath.units.meters_per_second = 9.0) -> None

        Constructs a linear time-varying unicycle controller.

        See
        https://docs.wpilib.org/en/stable/docs/software/advanced-controls/state-space/state-space-intro.html#lqr-tuning
        for how to select the tolerances.

        :param Qelems:      The maximum desired error tolerance for each state.
        :param Relems:      The maximum desired control effort for each input.
        :param dt:          Discretization timestep.
        :param maxVelocity: The maximum velocity for the controller gain lookup
                            table.
                            @throws std::domain_error if maxVelocity <= 0 m/s or >= 15 m/s.
        """
        super().__init__(*args, **kwargs)

    def calculate_robot_relative_speeds(self, current_pose: Pose2d,
                                     target_state: PathPlannerTrajectoryState) -> ChassisVelocities:
        """
        Calculates the next output of the path following controller

        :param current_pose: The current robot pose
        :param target_state: The desired trajectory state
        :return: The next robot relative output of the path following controller
        """
        self._last_error = current_pose.translation().distance(target_state.pose.translation())

        return self.calculate(current_pose, target_state.pose, target_state.linear_velocity,
                              target_state.field_speeds.omega)

    def reset(self, current_pose: Pose2d, current_speeds: ChassisVelocities) -> None:
        """
        Resets the controller based on the current state of the robot

        :param current_pose: Current robot pose
        :param current_speeds: Current robot relative chassis speeds
        """
        self._last_error = 0.0

    def get_positional_error(self) -> float:
        """
        Get the current positional error between the robot's actual and target positions

        :return: Positional error, in meters
        """
        return self._last_error

    def is_holonomic(self) -> bool:
        """
        Is this controller for holonomic drivetrains? Used to handle some differences in functionality in the path following command.

        :return: True if this controller is for a holonomic drive train
        """
        return False
