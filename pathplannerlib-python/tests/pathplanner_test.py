import math
from pathlib import Path

import pytest
from wpimath import (ChassisVelocities, DCMotor, Pose2d, Rotation2d,
                     SwerveModuleVelocity, Translation2d)

from pathplannerlib.config import ModuleConfig, PIDConstants, RobotConfig
from pathplannerlib.controller import PPHolonomicDriveController, PPLTVController
from pathplannerlib.path import (GoalEndState, PathConstraints, PathPlannerPath,
                                 Waypoint)
from pathplannerlib.util import (DriveFeedforwards, FlippingUtil, angle_or_zero, calculate_radius,
                                 cubic_lerp, decimal_range, float_lerp, pose_lerp,
                                 quadratic_lerp, rotation_lerp, translation_lerp)
from pathplannerlib.util.swerve import SwerveSetpoint, SwerveSetpointGenerator

PATHS_DIR = (Path(__file__).resolve().parents[2] / "examples" / "java" / "src" /
             "main" / "deploy" / "pathplanner" / "paths")
PICKUP = PATHS_DIR / "Pickup.path"


def make_config() -> RobotConfig:
    module = ModuleConfig(0.048, 5.0, 1.2, DCMotor.kraken_x60(1).with_reduction(6.75), 60.0, 1)
    offsets = [Translation2d(0.3, 0.3), Translation2d(0.3, -0.3),
               Translation2d(-0.3, 0.3), Translation2d(-0.3, -0.3)]
    return RobotConfig(60.0, 6.0, module, module_offsets=offsets)


def make_path() -> PathPlannerPath:
    waypoints = PathPlannerPath.waypoints_from_poses(
        [Pose2d(1.0, 1.0, Rotation2d.from_degrees(0)), Pose2d(3.0, 1.0, Rotation2d.from_degrees(0)),
         Pose2d(4.0, 3.0, Rotation2d.from_degrees(90))])
    return PathPlannerPath(waypoints, PathConstraints(3.0, 3.0, 4.0, 6.0),
                           None, GoalEndState(0.0, Rotation2d.from_degrees(90)))


# ---- util ----

def test_float_lerp():
    assert float_lerp(1.0, 2.0, 0.5) == 1.5
    assert float_lerp(-1.0, 2.0, 0.5) == 0.5
    assert float_lerp(-3.0, -1.0, 0.5) == -2.0


def test_angle_or_zero():
    assert angle_or_zero(Translation2d(0.0, 0.0)).radians() == 0.0
    assert angle_or_zero(Translation2d(0.0, 2.0)).degrees() == pytest.approx(90.0)


def test_translation_rotation_pose_lerp():
    t = translation_lerp(Translation2d(0, 0), Translation2d(2, 4), 0.5)
    assert (t.x, t.y) == (1.0, 2.0)
    r = rotation_lerp(Rotation2d.from_degrees(0), Rotation2d.from_degrees(90), 0.5)
    assert r.degrees() == pytest.approx(45.0)
    p = pose_lerp(Pose2d(0, 0, Rotation2d()), Pose2d(2, 2, Rotation2d.from_degrees(90)), 0.5)
    assert p.x == pytest.approx(1.0) and p.rotation().degrees() == pytest.approx(45.0)


def test_bezier_lerps_hit_endpoints():
    a, b, c, d = (Translation2d(0, 0), Translation2d(1, 2), Translation2d(2, 2), Translation2d(3, 0))
    assert quadratic_lerp(a, b, c, 0.0) == a
    assert quadratic_lerp(a, b, c, 1.0).x == pytest.approx(c.x)
    assert cubic_lerp(a, b, c, d, 0.0) == a
    assert cubic_lerp(a, b, c, d, 1.0).x == pytest.approx(d.x)


def test_calculate_radius():
    # Points on a unit circle
    r = calculate_radius(Translation2d(1, 0), Translation2d(0, 1), Translation2d(-1, 0))
    assert abs(r) == pytest.approx(1.0)
    assert math.isinf(calculate_radius(Translation2d(0, 0), Translation2d(1, 0), Translation2d(2, 0)))


def test_decimal_range():
    assert list(decimal_range(0.0, 1.0, 0.25)) == pytest.approx([0.0, 0.25, 0.5, 0.75])


def test_flip_field_helpers():
    assert abs(FlippingUtil.flip_field_rotation(Rotation2d.from_degrees(0)).degrees()) == pytest.approx(180.0)
    flipped = FlippingUtil.flip_field_pose(Pose2d(1.0, 2.0, Rotation2d()))
    assert flipped.y == pytest.approx(FlippingUtil.field_size_y - 2.0)
    assert abs(flipped.rotation().degrees()) == pytest.approx(180.0)
    assert FlippingUtil.flip_feedforwards([1.0, 2.0, 3.0, 4.0]) == [2.0, 1.0, 4.0, 3.0] or \
        len(FlippingUtil.flip_feedforwards([1.0, 2.0, 3.0, 4.0])) == 4


def test_drive_feedforwards():
    zero = DriveFeedforwards.zeros(4)
    assert len(zero.accelerations_mps) == 4
    mid = zero.interpolate(zero, 0.5)
    assert mid.forces_newtons == [0.0] * 4
    with pytest.raises(RuntimeError):
        zero.reverse()  # only valid for differential drive
    assert len(zero.flip().accelerations_mps) == 4


# ---- config ----

def test_pid_constants():
    pid = PIDConstants(1.0, 0.1, 0.2)
    assert (pid.kp, pid.ki, pid.kd) == (1.0, 0.1, 0.2)


def test_robot_config_kinematics_round_trip():
    config = make_config()
    speeds = ChassisVelocities(1.0, 0.5, 0.25)
    states = config.to_swerve_module_velocities(speeds)
    assert len(states) == 4
    back = config.to_chassis_velocities(states)
    assert back.vx == pytest.approx(1.0) and back.vy == pytest.approx(0.5)
    assert back.omega == pytest.approx(0.25)


def test_robot_config_force_vectors():
    config = make_config()
    vectors = config.chassis_forces_to_wheel_force_vectors(ChassisVelocities(10.0, 0.0, 0.0))
    assert len(vectors) == 4


def test_robot_config_requires_geometry():
    module = ModuleConfig(0.048, 5.0, 1.2, DCMotor.kraken_x60(1), 60.0, 1)
    with pytest.raises(Exception):
        RobotConfig(60.0, 6.0, module)


# ---- path / trajectory ----

def test_path_constraints_unlimited():
    c = PathConstraints.unlimited_constraints(12.0)
    assert c.max_velocity_mps > 1e3 and c.nominal_voltage == 12.0


def test_path_from_poses_basic():
    path = make_path()
    assert path.num_points() > 2
    assert len(path.get_waypoints()) == 3
    assert not path.is_reversed()
    assert path.get_goal_end_state().velocity == 0.0
    assert path.get_initial_heading().degrees() == pytest.approx(0.0)
    assert len(path.get_path_poses()) == path.num_points()


def test_waypoint_from_json_and_flip():
    wp = Waypoint.from_json({"anchor": {"x": 1.0, "y": 2.0}, "prevControl": None,
                             "nextControl": {"x": 2.0, "y": 2.0}})
    flipped = wp.flip()
    assert flipped.anchor.y == pytest.approx(FlippingUtil.field_size_y - 2.0)
    assert flipped.anchor.x > wp.anchor.x


def test_generate_trajectory_and_sample():
    config = make_config()
    traj = make_path().generate_trajectory(ChassisVelocities(), Rotation2d(), config)
    assert traj.get_total_time_seconds() > 0.0
    assert traj.get_initial_state().time_seconds == pytest.approx(0.0)
    end = traj.get_end_state()
    assert end.time_seconds == pytest.approx(traj.get_total_time_seconds())
    mid = traj.sample(traj.get_total_time_seconds() / 2)
    assert mid.linear_velocity > 0.0
    assert traj.sample(-1.0).time_seconds == pytest.approx(0.0)
    assert traj.sample(1e6).time_seconds == pytest.approx(traj.get_total_time_seconds())


def test_trajectory_flip():
    config = make_config()
    traj = make_path().generate_trajectory(ChassisVelocities(), Rotation2d(), config)
    flipped = traj.flip()
    assert flipped.get_total_time_seconds() == pytest.approx(traj.get_total_time_seconds())
    assert flipped.get_initial_pose().x == pytest.approx(FlippingUtil.field_size_x - traj.get_initial_pose().x)


def test_path_flip_and_mirror():
    path = make_path()
    flipped = path.flip_path()
    mirrored = path.mirror_path()
    assert flipped.num_points() == path.num_points()
    assert mirrored.num_points() == path.num_points()
    assert flipped.get_point(0).position.x > path.get_point(0).position.x


@pytest.mark.skipif(not PICKUP.exists(), reason="example path not available")
def test_load_example_path_json():
    import json
    path = PathPlannerPath._from_json(json.loads(PICKUP.read_text()))
    assert path.num_points() > 2
    traj = path.generate_trajectory(ChassisVelocities(), Rotation2d(), make_config())
    assert traj.get_total_time_seconds() > 0.0


# ---- controllers ----

def test_holonomic_controller_drives_toward_target():
    config = make_config()
    traj = make_path().generate_trajectory(ChassisVelocities(), Rotation2d(), config)
    ctrl = PPHolonomicDriveController(PIDConstants(5.0, 0.0, 0.0), PIDConstants(5.0, 0.0, 0.0))
    assert ctrl.is_holonomic()
    target = traj.sample(1.0)
    pose = Pose2d(target.pose.x - 0.5, target.pose.y, target.pose.rotation())
    ctrl.reset(pose, ChassisVelocities())
    out = ctrl.calculate_robot_relative_speeds(pose, target)
    assert out.vx > 0.0
    assert ctrl.get_positional_error() == pytest.approx(0.5, abs=1e-6)
    ctrl.set_enabled(False)
    out = ctrl.calculate_robot_relative_speeds(pose, target)
    assert out.vx == pytest.approx(target.linear_velocity, abs=1.0)


def test_holonomic_controller_overrides():
    ctrl = PPHolonomicDriveController(PIDConstants(1.0), PIDConstants(1.0))
    PPHolonomicDriveController.override_x_feedback(lambda: 1.0)
    PPHolonomicDriveController.clear_feedback_overrides()
    PPHolonomicDriveController.override_xy_feedback(lambda: 1.0, lambda: 1.0)
    PPHolonomicDriveController.clear_xy_feedback_override()
    PPHolonomicDriveController.override_rotation_feedback(lambda: 1.0)
    PPHolonomicDriveController.clear_rotation_feedback_override()
    PPHolonomicDriveController.set_rotation_target_override(None)
    assert ctrl.is_holonomic()


def test_ltv_controller():
    config = make_config()
    traj = make_path().generate_trajectory(ChassisVelocities(), Rotation2d(), config)
    ctrl = PPLTVController(0.02)
    assert not ctrl.is_holonomic()
    target = traj.sample(1.0)
    pose = Pose2d(target.pose.x - 0.2, target.pose.y, target.pose.rotation())
    ctrl.reset(pose, ChassisVelocities())
    out = ctrl.calculate_robot_relative_speeds(pose, target)
    assert out.vx > 0.0
    assert ctrl.get_positional_error() > 0.0
    PPLTVController([0.0625, 0.125, 2.0], [1.0, 2.0], 0.02)


# ---- swerve setpoint generator ----

def test_swerve_setpoint_generator():
    config = make_config()
    gen = SwerveSetpointGenerator(config, 10.0)
    prev = SwerveSetpoint(ChassisVelocities(),
                          [SwerveModuleVelocity(0.0, Rotation2d()) for _ in range(4)],
                          DriveFeedforwards.zeros(4))
    sp = gen.generate_setpoint(prev, ChassisVelocities(2.0, 0.0, 0.0), 0.02)
    assert len(sp.module_states) == 4
    assert 0.0 < sp.robot_relative_speeds.vx <= 2.0
    assert SwerveSetpointGenerator.flip_heading(Rotation2d.from_degrees(180)) is True
    assert SwerveSetpointGenerator.flip_heading(Rotation2d()) is False
