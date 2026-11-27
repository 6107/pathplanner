import math
from dataclasses import dataclass, field
from enum import Enum

from wpimath import ChassisVelocities, Pose2d, Rotation2d, Translation2d


def angle_or_zero(translation: Translation2d) -> Rotation2d:
    """
    Get the angle of a translation, or a zero rotation if the translation has zero length.

    :param translation: The translation
    :return: The angle of the translation, or Rotation2d() for a zero-length translation
    """
    angle = translation.angle()
    return angle if angle is not None else Rotation2d()


def translation2d_from_json(translation_json: dict) -> Translation2d:
    """
    Create a Translation2d from JSON with x and y keys.

    :param translation_json: JSON dictionary
    :return: The Translation2d
    """
    x = float(translation_json["x"])
    y = float(translation_json["y"])
    return Translation2d(x, y)


class FieldSymmetry(Enum):
    """Symmetry type of the field used when flipping poses."""

    kRotational = 1
    kMirrored = 2


@dataclass(frozen=True)
class DriveFeedforwards:
    """Feedforward values for each drive module."""

    accelerations_mps: list[float] = field(default_factory=list)
    forces_newtons: list[float] = field(default_factory=list)
    torque_currents_amps: list[float] = field(default_factory=list)
    robot_relative_forces_x_newtons: list[float] = field(default_factory=list)
    robot_relative_forces_y_newtons: list[float] = field(default_factory=list)

    @staticmethod
    def zeros(num_modules: int) -> DriveFeedforwards:
        """
        Create drive feedforwards consisting of all zeros

        :param num_modules: Number of drive modules
        :return: Zero feedforwards
        """
        return DriveFeedforwards(
            [0.0] * num_modules,
            [0.0] * num_modules,
            [0.0] * num_modules,
            [0.0] * num_modules,
            [0.0] * num_modules
        )

    def interpolate(self, end_val: DriveFeedforwards, t: float) -> DriveFeedforwards:
        """
        Linearly interpolate between feedforwards.

        :param end_val: Ending feedforwards
        :param t: Interpolation fraction [0, 1]
        :return: Interpolated feedforwards
        """
        return DriveFeedforwards(
            DriveFeedforwards._interpolate_list(self.accelerations_mps, end_val.accelerations_mps, t),
            DriveFeedforwards._interpolate_list(self.forces_newtons, end_val.forces_newtons, t),
            DriveFeedforwards._interpolate_list(self.torque_currents_amps, end_val.torque_currents_amps, t),
            DriveFeedforwards._interpolate_list(
                self.robot_relative_forces_x_newtons, end_val.robot_relative_forces_x_newtons, t
            ),
            DriveFeedforwards._interpolate_list(
                self.robot_relative_forces_y_newtons, end_val.robot_relative_forces_y_newtons, t
            ),
        )

    def reverse(self) -> DriveFeedforwards:
        """
        Reverse the feedforwards for driving backwards. This should only be used for differential drive robots.

        :return: Reversed feedforwards
        """
        if len(self.accelerations_mps) != 2:
            raise RuntimeError("Feedforwards should only be reversed for differential drive trains")
        return DriveFeedforwards(
            [-self.accelerations_mps[1], -self.accelerations_mps[0]],
            [-self.forces_newtons[1], -self.forces_newtons[0]],
            [-self.torque_currents_amps[1], -self.torque_currents_amps[0]],
            [-self.robot_relative_forces_x_newtons[1], -self.robot_relative_forces_x_newtons[0]],
            [-self.robot_relative_forces_y_newtons[1], -self.robot_relative_forces_y_newtons[0]],
        )

    def flip(self) -> DriveFeedforwards:
        """
        Flip the feedforwards for the other side of the field. Only does anything if mirrored symmetry is used

        :return: Flipped feedforwards
        """
        return DriveFeedforwards(
            FlippingUtil.flip_feedforwards(self.accelerations_mps),
            FlippingUtil.flip_feedforwards(self.forces_newtons),
            FlippingUtil.flip_feedforwards(self.torque_currents_amps),
            FlippingUtil.flip_feedforward_xs(self.robot_relative_forces_x_newtons),
            FlippingUtil.flip_feedforward_ys(self.robot_relative_forces_y_newtons),
        )

    @staticmethod
    def _interpolate_list(a: list[float], b: list[float], t: float) -> list[float]:
        """Internal: interpolate list."""
        return [float_lerp(a[i], b[i], t) for i in range(len(a))]


class FlippingUtil:
    """Utilities for flipping poses and values between alliances."""

    symmetry_type: FieldSymmetry = FieldSymmetry.kRotational
    field_size_x: float = 16.54
    field_size_y: float = 8.07  # Feet to meters

    @staticmethod
    def flip_field_position(pos: Translation2d) -> Translation2d:
        """
        Flip a field position to the other side of the field, maintaining a blue alliance origin

        :param pos: The position to flip
        :return: The flipped position
        """
        if FlippingUtil.symmetry_type == FieldSymmetry.kMirrored:
            return Translation2d(FlippingUtil.field_size_x - pos.x, pos.y)
        else:
            return Translation2d(FlippingUtil.field_size_x - pos.x, FlippingUtil.field_size_y - pos.y)

    @staticmethod
    def flip_field_rotation(rotation: Rotation2d) -> Rotation2d:
        """
        Flip a field rotation to the other side of the field, maintaining a blue alliance origin

        :param rotation: The rotation to flip
        :return: The flipped rotation
        """
        if FlippingUtil.symmetry_type == FieldSymmetry.kMirrored:
            return Rotation2d(math.pi) - rotation
        else:
            return rotation - Rotation2d(math.pi)

    @staticmethod
    def flip_field_pose(pose: Pose2d) -> Pose2d:
        """
        Flip a field pose to the other side of the field, maintaining a blue alliance origin

        :param pose: The pose to flip
        :return: The flipped pose
        """
        return Pose2d(
            FlippingUtil.flip_field_position(pose.translation()), FlippingUtil.flip_field_rotation(pose.rotation())
        )

    @staticmethod
    def flip_field_speeds(field_speeds: ChassisVelocities) -> ChassisVelocities:
        """
        Flip field relative chassis speeds for the other side of the field, maintaining a blue alliance origin

        :param field_speeds: Field relative chassis speeds
        :return: Flipped speeds
        """
        if FlippingUtil.symmetry_type == FieldSymmetry.kMirrored:
            return ChassisVelocities(-field_speeds.vx, field_speeds.vy, -field_speeds.omega)
        else:
            return ChassisVelocities(-field_speeds.vx, -field_speeds.vy, field_speeds.omega)

    @staticmethod
    def flip_feedforwards(feedforwards: list[float]) -> list[float]:
        """
        Flip a list of drive feedforwards for the other side of the field.
        Only does anything if mirrored symmetry is used

        :param feedforwards: List of drive feedforwards
        :return: The flipped feedforwards
        """
        if FlippingUtil.symmetry_type == FieldSymmetry.kMirrored:
            if len(feedforwards) == 4:
                return [feedforwards[1], feedforwards[0], feedforwards[3], feedforwards[2]]
            elif len(feedforwards) == 2:
                return [feedforwards[1], feedforwards[0]]
        return feedforwards

    @staticmethod
    def flip_feedforward_xs(feedforward_xs: list[float]) -> list[float]:
        """
        Flip a list of drive feedforward X components for the other side of
        the field. Only does anything if mirrored symmetry is used

        :param feedforward_xs: List of drive feedforward X components
        :return: The flipped feedforward X components
        """
        return FlippingUtil.flip_feedforwards(feedforward_xs)

    @staticmethod
    def flip_feedforward_ys(feedforward_ys: list[float]) -> list[float]:
        """
        Flip a list of drive feedforward Y components for the other side of
        the field. Only does anything if mirrored symmetry is used

        :param feedforward_ys: List of drive feedforward Y components
        :return: The flipped feedforward Y components
        """
        flipped_feedforward_ys = FlippingUtil.flip_feedforwards(feedforward_ys)
        if FlippingUtil.symmetry_type == FieldSymmetry.kMirrored:
            return [-feedforward for feedforward in flipped_feedforward_ys]
        return flipped_feedforward_ys


def float_lerp(start_val: float, end_val: float, t: float) -> float:
    """
    Interpolate between two floats

    :param start_val: Start value
    :param end_val: End value
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    return start_val + (end_val - start_val) * t


def translation_lerp(a: Translation2d, b: Translation2d, t: float) -> Translation2d:
    """
    Linear interpolation between two Translation2ds

    :param a: Start value
    :param b: End value
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    return a + ((b - a) * t)


def rotation_lerp(a: Rotation2d, b: Rotation2d, t: float) -> Rotation2d:
    """
    Interpolate between two Rotation2ds

    :param a: Start value
    :param b: End value
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    return a + ((b - a) * t)


def pose_lerp(a: Pose2d, b: Pose2d, t: float) -> Pose2d:
    """
    Interpolate between two Pose2ds

    :param a: Start value
    :param b: End value
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    return a + ((b - a) * t)


def quadratic_lerp(a: Translation2d, b: Translation2d, c: Translation2d, t: float) -> Translation2d:
    """
    Quadratic interpolation between Translation2ds

    :param a: Position 1
    :param b: Position 2
    :param c: Position 3
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    p0 = translation_lerp(a, b, t)
    p1 = translation_lerp(b, c, t)
    return translation_lerp(p0, p1, t)


def cubic_lerp(a: Translation2d, b: Translation2d, c: Translation2d, d: Translation2d, t: float) -> Translation2d:
    """
    Cubic interpolation between Translation2ds

    :param a: Position 1
    :param b: Position 2
    :param c: Position 3
    :param d: Position 4
    :param t: Interpolation factor (0.0-1.0)
    :return: Interpolated value
    """
    p0 = quadratic_lerp(a, b, c, t)
    p1 = quadratic_lerp(b, c, d, t)
    return translation_lerp(p0, p1, t)


def calculate_radius(a: Translation2d, b: Translation2d, c: Translation2d) -> float:
    """
    Calculate the curve radius given 3 points on the curve

    :param a: Point A
    :param b: Point B
    :param c: Point C
    :return: Curve radius
    """
    vba = a - b
    vbc = c - b
    cross_z = (vba.x * vbc.x) - (vba.x * vbc.x)
    sign = 1 if cross_z < 0 else -1

    ab = a.distance(b)
    bc = b.distance(c)
    ac = a.distance(c)

    p = (ab + bc + ac) / 2
    area = math.sqrt(math.fabs(p * (p - ab) * (p - bc) * (p - ac)))
    if area == 0:
        return float("inf")
    return sign * (ab * bc * ac) / (4 * area)


def decimal_range(start: float, stop: float, increment: float):
    """
    Generate floats from start (inclusive) to stop (exclusive).

    :param start: Start value
    :param stop: Stop value
    :param increment: Step size
    """
    while start < stop and not math.isclose(start, stop):
        yield start
        start += increment
