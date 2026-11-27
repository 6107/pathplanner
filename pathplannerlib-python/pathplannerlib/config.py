import json
import os
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from wpilib import get_deploy_directory
from wpimath import (
    ChassisVelocities,
    DCMotor,
    DifferentialDriveKinematics,
    DifferentialDriveWheelVelocities,
    Rotation2d,
    SwerveDrive4Kinematics,
    SwerveModuleVelocity,
    Translation2d,
)

from .util import angle_or_zero


@dataclass
class PIDConstants:
    """
    PID constants used to create PID controllers

    Args:
        kp (float): P
        ki (float): I
        kd (float): D
        i_zone (float): Integral range
    """

    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0
    i_zone: float = 0.0


class ModuleConfig:
    """Configuration of a single swerve/differential drive module."""

    wheel_radius_meters: float
    max_drive_velocity_mps: float
    wheel_cof: float
    drive_motor: DCMotor
    drive_current_limit: float

    max_drive_velocity_rad_per_sec: float
    torque_loss: float

    def __init__(
        self,
        wheel_radius_meters: float,
        max_drive_velocity_mps: float,
        wheel_cof: float,
        drive_motor: DCMotor,
        drive_current_limit: float,
        num_motors: int,
    ):
        """
        Configuration of a robot drive module. This can either be a swerve module,
        or one side of a differential drive train.

        :param wheel_radius_meters: Radius of the drive wheels, in meters.
        :param max_drive_velocity_mps: The max speed that the drive motor can reach while actually driving the robot at full output, in M/S.
        :param wheel_cof: The coefficient of friction between the drive wheel and the carpet. If you are unsure, just use a placeholder value of 1.0.
        :param drive_motor: The DCMotor representing the drive motor gearbox, including gear reduction
        :param drive_current_limit: The current limit of the drive motor, in Amps
        :param num_motors: The number of motors per module. For swerve, this is 1. For differential, this is usually 2.
        """
        self.wheel_radius_meters = wheel_radius_meters
        self.max_drive_velocity_mps = max_drive_velocity_mps
        self.wheel_cof = wheel_cof
        self.drive_motor = drive_motor
        self.drive_current_limit = drive_current_limit * num_motors

        self.max_drive_velocity_rad_per_sec = self.max_drive_velocity_mps / self.wheel_radius_meters
        max_speed_current_draw = self.drive_motor.current(self.max_drive_velocity_rad_per_sec, 12.0)
        self.torque_loss = max(self.drive_motor.torque(min(max_speed_current_draw, self.drive_current_limit)), 0.0)


class RobotConfig:
    """Physical configuration of the robot used for trajectory generation."""

    mass_kg: float
    MOI: float
    module_config: ModuleConfig

    module_locations: list[Translation2d]
    is_holonomic: bool

    num_modules: int
    module_pivot_distance: list[float]
    wheel_friction_force: float
    max_torque_friction: float

    _swerve_kinematics: SwerveDrive4Kinematics | None
    _diff_kinematics: DifferentialDriveKinematics | None
    _force_kinematics: NDArray

    def __init__(
        self,
        mass_kg: float,
        MOI: float,
        module_config: ModuleConfig,
        module_offsets: list[Translation2d] = None,
        trackwidth_meters: float = None,
    ):
        """
        Create a robot config object. Either module_offsets(for swerve robots) or trackwidth_meters(for diff drive robots) must be given.

        :param mass_kg: The mass of the robot, including bumpers and battery, in KG
        :param MOI: The moment of inertia of the robot, in KG*M^2
        :param module_config: The drive module config
        :param module_offsets: The locations of the module relative to the physical center of the robot. Only robots with 4 modules are supported, and they should be in FL, FR, BL, BR order. Only used for swerve robots.
        :param trackwidth_meters: The distance between the left and right side of the drivetrain, in meters. Only used for diff drive robots
        """
        self.mass_kg = mass_kg
        self.MOI = MOI
        self.module_config = module_config

        if trackwidth_meters is not None:
            self.module_locations = [
                Translation2d(0.0, trackwidth_meters / 2.0),
                Translation2d(0.0, -trackwidth_meters / 2.0),
            ]
            self._swerve_kinematics = None
            self._diff_kinematics = DifferentialDriveKinematics(trackwidth_meters)
            self.is_holonomic = False
        elif module_offsets is not None:
            self.module_locations = module_offsets
            self._swerve_kinematics = SwerveDrive4Kinematics(
                self.module_locations[0],
                self.module_locations[1],
                self.module_locations[2],
                self.module_locations[3],
            )
            self._diff_kinematics = None
            self.is_holonomic = True
        else:
            raise ValueError(
                "Either moduleOffsets(for swerve robots) or trackwidthMeters(for diff drive robots) must be given"
            )

        self.num_modules = len(self.module_locations)
        self.module_pivot_distance = [t.norm() for t in self.module_locations]
        self.wheel_friction_force = self.module_config.wheel_cof * ((self.mass_kg / self.num_modules) * 9.8)
        self.max_torque_friction = self.wheel_friction_force * self.module_config.wheel_radius_meters

        self._force_kinematics = np.zeros((self.num_modules * 2, 3))
        for i in range(self.num_modules):
            mod_pos_reciprocal = Translation2d(
                1.0 / self.module_locations[i].norm(), angle_or_zero(self.module_locations[i])
            )
            self._force_kinematics[i * 2] = [1.0, 0.0, -mod_pos_reciprocal.y]
            self._force_kinematics[i * 2 + 1] = [0.0, 1.0, mod_pos_reciprocal.x]

    def to_swerve_module_velocities(self, speeds: ChassisVelocities) -> list[SwerveModuleVelocity]:
        """
        Convert robot-relative chassis speeds to a list of swerve module states. This will use
        differential kinematics for diff drive robots, then convert the wheel speeds to module states.

        :param speeds: Robot-relative chassis speeds
        :return: List of swerve module states
        """
        if self.is_holonomic:
            return self._swerve_kinematics.to_swerve_module_velocities(speeds)
        else:
            wheel_speeds = self._diff_kinematics.to_wheel_velocities(speeds)
            return [
                SwerveModuleVelocity(wheel_speeds.left, Rotation2d()),
                SwerveModuleVelocity(wheel_speeds.right, Rotation2d()),
            ]

    def to_chassis_velocities(self, states: list[SwerveModuleVelocity]) -> ChassisVelocities:
        """
        Convert a list of swerve module states to robot-relative chassis speeds. This will use
        differential kinematics for diff drive robots.

        :param states: List of swerve module states
        :return: Robot-relative chassis speeds
        """
        if self.is_holonomic:
            return self._swerve_kinematics.to_chassis_velocities(states)
        else:
            wheel_speeds = DifferentialDriveWheelVelocities(states[0].velocity, states[1].velocity)
            return self._diff_kinematics.to_chassis_velocities(wheel_speeds)

    def chassis_forces_to_wheel_force_vectors(self, chassis_forces: ChassisVelocities) -> list[Translation2d]:
        """
        Convert chassis forces (passed as ChassisVelocities) to individual wheel force vectors

        :param chassis_forces: The linear X/Y force and torque acting on the whole robot
        :return: List of individual wheel force vectors
        """
        chassis_force_vector = np.array([chassis_forces.vx, chassis_forces.vy, chassis_forces.omega]).reshape((3, 1))

        # Divide the chassis force vector by num_modules since force is additive. All module forces will
        # add up to the chassis force
        module_force_matrix = np.matmul(self._force_kinematics, (chassis_force_vector / self.num_modules))

        force_vectors = []
        for m in range(self.num_modules):
            x = module_force_matrix[m * 2][0]
            y = module_force_matrix[m * 2 + 1][0]

            force_vectors.append(Translation2d(x, y))

        return force_vectors

    @staticmethod
    def from_gui_settings() -> RobotConfig:
        """
        Load the robot config from the shared settings file created by the GUI

        :return: RobotConfig matching the robot settings in the GUI
        """
        file_path = os.path.join(get_deploy_directory(), "pathplanner", "settings.json")

        with open(file_path, "r") as f:
            settings_json = json.loads(f.read())

            is_holonomic = bool(settings_json["holonomicMode"])
            mass_kg = float(settings_json["robotMass"])
            MOI = float(settings_json["robotMOI"])
            wheel_radius = float(settings_json["driveWheelRadius"])
            gearing = float(settings_json["driveGearing"])
            max_drive_speed = float(settings_json["maxDriveSpeed"])
            wheel_cof = float(settings_json["wheelCOF"])
            drive_motor = str(settings_json["driveMotorType"])
            drive_current_limit = float(settings_json["driveCurrentLimit"])

            num_motors = 1 if is_holonomic else 2
            gearbox = None
            if drive_motor == "krakenX60":
                gearbox = DCMotor.kraken_x60(num_motors)
            elif drive_motor == "krakenX60FOC":
                gearbox = DCMotor.kraken_x60_foc(num_motors)
            elif drive_motor == "falcon500":
                gearbox = DCMotor.falcon500(num_motors)
            elif drive_motor == "falcon500FOC":
                gearbox = DCMotor.falcon500_foc(num_motors)
            elif drive_motor == "vortex":
                gearbox = DCMotor.neo_vortex(num_motors)
            elif drive_motor == "NEO":
                gearbox = DCMotor.neo(num_motors)
            elif drive_motor == "CIM":
                gearbox = DCMotor.cim(num_motors)
            elif drive_motor == "miniCIM":
                gearbox = DCMotor.mini_cim(num_motors)
            else:
                raise ValueError(f"Unknown motor type: {drive_motor}")
            gearbox = gearbox.with_reduction(gearing)

            module_config = ModuleConfig(
                wheel_radius, max_drive_speed, wheel_cof, gearbox, drive_current_limit, num_motors
            )

            if is_holonomic:
                module_offsets = [
                    Translation2d(float(settings_json["flModuleX"]), float(settings_json["flModuleY"])),
                    Translation2d(float(settings_json["frModuleX"]), float(settings_json["frModuleY"])),
                    Translation2d(float(settings_json["blModuleX"]), float(settings_json["blModuleY"])),
                    Translation2d(float(settings_json["brModuleX"]), float(settings_json["brModuleY"])),
                ]

                return RobotConfig(mass_kg, MOI, module_config, module_offsets=module_offsets)
            else:
                trackwidth = float(settings_json["robotTrackwidth"])

                return RobotConfig(mass_kg, MOI, module_config, trackwidth_meters=trackwidth)
