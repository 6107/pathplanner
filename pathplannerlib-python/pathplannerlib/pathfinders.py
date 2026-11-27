from __future__ import annotations

from typing import List, Tuple, Dict, Set, Union
from dataclasses import dataclass
from wpimath import Translation2d, Pose2d
import time

from .util import angle_or_zero
from .path import PathConstraints, GoalEndState, PathPlannerPath, Waypoint
import math
from threading import Thread, RLock
import os
from wpilib import get_deploy_directory
import json


class Pathfinder:
    """Interface for pathfinding implementations."""
    def is_new_path_available(self) -> bool:
        """
        Get if a new path has been calculated since the last time a path was retrieved

        :return: True if a new path is available
        """
        raise NotImplementedError

    def get_current_path(self, constraints: PathConstraints, goal_end_state: GoalEndState) -> Union[
        PathPlannerPath, None]:
        """
        Get the most recently calculated path

        :param constraints: The path constraints to use when creating the path
        :param goal_end_state: The goal end state to use when creating the path
        :return: The PathPlannerPath created from the points calculated by the pathfinder
        """
        raise NotImplementedError

    def set_start_position(self, start_position: Translation2d) -> None:
        """
        Set the start position to pathfind from

        :param start_position: Start position on the field. If this is within an obstacle it will be moved to the nearest non-obstacle node.
        """
        raise NotImplementedError

    def set_goal_position(self, goal_position: Translation2d) -> None:
        """
        Set the goal position to pathfind to

        :param goal_position: Goal position on the field. f this is within an obstacle it will be moved to the nearest non-obstacle node.
        """
        raise NotImplementedError

    def set_dynamic_obstacles(self, obs: List[Tuple[Translation2d, Translation2d]],
                            current_robot_pos: Translation2d) -> None:
        """
        Set the dynamic obstacles that should be avoided while pathfinding.

        :param obs: A List of Translation2d pairs representing obstacles. Each Translation2d represents opposite corners of a bounding box.
        :param current_robot_pos: The current position of the robot. This is needed to change the start position of the path to properly avoid obstacles
        """
        raise NotImplementedError


@dataclass(frozen=True)
class GridPosition:
    """Node position in the pathfinding navigation grid."""
    x: int
    y: int

    def __eq__(self, other):
        """Compare for equality with another object."""
        return isinstance(other, GridPosition) and other.x == self.x and other.y == self.y

    def __hash__(self):
        """Hash for use in sets and dictionaries."""
        return self.x * 1000 + self.y

    def compare_to(self, o: GridPosition) -> int:
        """
        Compare to another grid position (-1, 0, 1).

        :param o: The other position
        :return: Comparison result
        """
        if self.x == o.x:
            if self.y == o.y:
                return 0
            return -1 if self.y < o.y else 1
        return -1 if self.x < o.x else 1


class LocalADStar(Pathfinder):
    """Local AD* pathfinder running in a background thread."""
    _SMOOTHING_ANCHOR_PCT: float = 0.8
    _SMOOTHING_CONTROL_PCT: float = 0.33
    _EPS: float = 2.5

    _field_length: float = 16.54
    _field_width: float = 8.02

    _node_size: float = 0.2

    _nodes_x: int = math.ceil(_field_length / _node_size)
    _nodes_y: int = math.ceil(_field_width / _node_size)

    _g: Dict[GridPosition, float] = {}
    _rhs: Dict[GridPosition, float] = {}
    _open: Dict[GridPosition, Tuple[float, float]] = {}
    _incons: Dict[GridPosition, Tuple[float, float]] = {}
    _closed: Set[GridPosition] = set()
    _static_obstacles: Set[GridPosition] = set()
    _dynamic_obstacles: Set[GridPosition] = set()
    _request_obstacles: Set[GridPosition] = set()

    _request_start: GridPosition
    _request_real_start_pos: Translation2d
    _request_goal: GridPosition
    _request_real_goal_pos: Translation2d

    _eps: float

    _planning_thread: Thread
    _request_minor: bool = True
    _request_major: bool = True
    _request_reset: bool = True
    _new_path_available: bool = True

    _path_lock: RLock = RLock()
    _request_lock: RLock = RLock()

    _current_waypoints: List[Waypoint] = []
    _current_path_full: List[GridPosition] = []

    def __init__(self):
        """Create a new instance."""
        self._planning_thread = Thread(target=self._run_thread, daemon=True)

        self._request_start = GridPosition(0, 0)
        self._request_real_start_pos = Translation2d(0, 0)
        self._request_goal = GridPosition(0, 0)
        self._request_real_goal_pos = Translation2d(0, 0)

        self._static_obstacles.clear()
        self._dynamic_obstacles.clear()

        try:
            file_path = os.path.join(get_deploy_directory(), 'pathplanner', 'navgrid.json')

            with open(file_path, 'r') as f:
                navgrid_json = json.loads(f.read())

                self._node_size = float(navgrid_json['nodeSizeMeters'])
                grid = navgrid_json['grid']

                self._nodes_y = len(grid)
                for row in range(len(grid)):
                    row_arr = grid[row]
                    if row == 0:
                        self._nodes_x = len(row_arr)
                    for col in range(len(row_arr)):
                        is_obstacle = row_arr[col]
                        if is_obstacle:
                            self._static_obstacles.add(GridPosition(col, row))

                field_size = navgrid_json['field_size']
                self._field_length = field_size['x']
                self._field_width = field_size['y']
        except:
            # Do nothing, use defaults
            pass

        self._request_obstacles.clear()
        self._request_obstacles.update(self._static_obstacles)
        self._request_obstacles.update(self._dynamic_obstacles)

        self._request_reset = True
        self._request_minor = True
        self._request_major = True

        self._new_path_available = False

        self._planning_thread.start()

    def is_new_path_available(self) -> bool:
        """
        Get if a new path has been calculated since the last time a path was retrieved

        :return: True if a new path is available
        """
        return self._new_path_available

    def get_current_path(self, constraints: PathConstraints, goal_end_state: GoalEndState) -> Union[
        PathPlannerPath, None]:
        """
        Get the most recently calculated path

        :param constraints: The path constraints to use when creating the path
        :param goal_end_state: The goal end state to use when creating the path
        :return: The PathPlannerPath created from the points calculated by the pathfinder
        """
        self._path_lock.acquire()
        waypoints = [w for w in self._current_waypoints]
        self._path_lock.release()

        self._new_path_available = False

        if len(waypoints) < 2:
            return None

        return PathPlannerPath(waypoints, constraints, None, goal_end_state)

    def set_start_position(self, start_position: Translation2d) -> None:
        """
        Set the start position to pathfind from

        :param start_position: Start position on the field. If this is within an obstacle it will be moved to the nearest non-obstacle node.
        """
        grid_pos = self._find_closest_non_obstacle(self._get_grid_pos(start_position), self._request_obstacles)

        if grid_pos is not None and grid_pos != self._request_start:
            self._request_lock.acquire()
            self._request_start = grid_pos
            self._request_real_start_pos = start_position

            self._request_minor = True
            self._new_path_available = False
            self._request_lock.release()

    def set_goal_position(self, goal_position: Translation2d) -> None:
        """
        Set the goal position to pathfind to

        :param goal_position: Goal position on the field. f this is within an obstacle it will be moved to the nearest non-obstacle node.
        """
        grid_pos = self._find_closest_non_obstacle(self._get_grid_pos(goal_position), self._request_obstacles)

        if grid_pos is not None:
            self._request_lock.acquire()
            self._request_goal = grid_pos
            self._request_real_goal_pos = goal_position

            self._request_minor = True
            self._request_major = True
            self._request_reset = True
            self._new_path_available = False
            self._request_lock.release()

    def set_dynamic_obstacles(self, obs: List[Tuple[Translation2d, Translation2d]],
                            current_robot_pos: Translation2d) -> None:
        """
        Set the dynamic obstacles that should be avoided while pathfinding.

        :param obs: A List of Translation2d pairs representing obstacles. Each Translation2d represents opposite corners of a bounding box.
        :param current_robot_pos: The current position of the robot. This is needed to change the start position of the path to properly avoid obstacles
        """
        new_obs = set()

        for obstacle in obs:
            grid_pos1 = self._get_grid_pos(obstacle[0])
            grid_pos2 = self._get_grid_pos(obstacle[1])

            min_x = min(grid_pos1.x, grid_pos2.x)
            max_x = max(grid_pos1.x, grid_pos2.x)

            min_y = min(grid_pos1.y, grid_pos2.y)
            max_y = max(grid_pos1.y, grid_pos2.y)

            for x in range(min_x, max_x + 1):
                for y in range(min_y, max_y + 1):
                    new_obs.add(GridPosition(x, y))

        self._dynamic_obstacles.clear()
        self._dynamic_obstacles.update(new_obs)
        self._request_lock.acquire()
        self._request_obstacles.clear()
        self._request_obstacles.update(self._static_obstacles)
        self._request_obstacles.update(self._dynamic_obstacles)
        self._request_lock.release()

        self._path_lock.acquire()
        recalculate = False
        for pos in self._current_path_full:
            if pos in self._request_obstacles:
                recalculate = True
                break
        self._path_lock.release()

        if recalculate:
            self.set_start_position(current_robot_pos)
            self.set_goal_position(self._request_real_goal_pos)

    def _run_thread(self) -> None:
        """Internal: run thread."""
        while True:
            try:
                self._request_lock.acquire()
                reset = self._request_reset
                minor = self._request_minor
                major = self._request_major
                start = self._request_start
                real_start = self._request_real_start_pos
                goal = self._request_goal
                real_goal = self._request_real_goal_pos
                obstacles = set()
                obstacles.update(self._request_obstacles)

                # Change the request booleans based on what will be done this loop
                if reset:
                    self._request_reset = False

                if minor:
                    self._request_minor = False
                elif major and (self._eps - 0.5) <= 1.0:
                    self._request_major = False
                self._request_lock.release()

                if reset or minor or major:
                    self._do_work(reset, minor, major, start, goal, real_start, real_goal, obstacles)
                else:
                    time.sleep(0.01)
            except:
                # Something messed up. Reset and hope for the best
                self._request_lock.acquire()
                self._request_reset = True
                self._request_lock.release()

    def _do_work(self, needs_reset: bool, do_minor: bool, do_major: bool, s_start: GridPosition, s_goal: GridPosition,
                real_start_pos: Translation2d, real_goal_pos: Translation2d, obstacles: Set[GridPosition]) -> None:
        """Internal: do work."""
        if needs_reset:
            self._reset(s_start, s_goal)

        if do_minor:
            self._compute_or_improve_path(s_start, s_goal, obstacles)

            path_positions = self._extract_path(s_start, s_goal, obstacles)
            waypoints = self._create_waypoints(path_positions, real_start_pos, real_goal_pos, obstacles)

            self._path_lock.acquire()
            self._current_path_full = path_positions
            self._current_waypoints = waypoints
            self._path_lock.release()

            self._new_path_available = False
        elif do_major:
            if self._eps > 1.0:
                self._eps -= 0.5
                self._open.update(self._incons)

                for key in self._open:
                    self._open[key] = self._key(key, s_start)
                self._closed.clear()
                self._compute_or_improve_path(s_start, s_goal, obstacles)

                path_positions = self._extract_path(s_start, s_goal, obstacles)
                waypoints = self._create_waypoints(path_positions, real_start_pos, real_goal_pos, obstacles)

                self._path_lock.acquire()
                self._current_path_full = path_positions
                self._current_waypoints = waypoints
                self._path_lock.release()

                self._new_path_available = True

    def _extract_path(self, s_start: GridPosition, s_goal: GridPosition, obstacles: Set[GridPosition]) -> List[
        GridPosition]:
        """Internal: extract path."""
        if s_goal == s_start:
            return []

        path = [s_start]

        s = s_start

        for k in range(200):
            g_list = {}

            for x in self._get_open_neighbors(s, obstacles):
                g_list[x] = self._g[x]

            min_entry = (s_goal, float('inf'))
            for key, val in g_list.items():
                if val < min_entry[1]:
                    min_entry = (key, val)
            s = min_entry[0]

            path.append(s)
            if s == s_goal:
                break

        return path

    def _create_waypoints(self, path: List[GridPosition], real_start_pos: Translation2d,
                         real_goal_pos: Translation2d, obstacles: Set[GridPosition]) -> List[Waypoint]:
        """Internal: create waypoints."""
        if len(path) == 0:
            return []

        simplified_path = [path[0]]
        for i in range(1, len(path) - 1):
            if not self._walkable(simplified_path[-1], path[i + 1], obstacles):
                simplified_path.append(path[i])
        simplified_path.append(path[-1])

        field_pos_path = [self._grid_pos_to_translation2d(pos) for pos in simplified_path]

        # Replace start and end positions with their real positions
        field_pos_path[0] = real_start_pos
        field_pos_path[-1] = real_goal_pos

        if len(field_pos_path) < 2:
            return []

        path_poses = [Pose2d(field_pos_path[0], angle_or_zero(field_pos_path[1] - field_pos_path[0]))]
        for i in range(1, len(field_pos_path) - 1):
            last = field_pos_path[i - 1]
            current = field_pos_path[i]
            next = field_pos_path[i + 1]

            anchor1 = ((current - last) * LocalADStar._SMOOTHING_ANCHOR_PCT) + last
            heading1 = angle_or_zero(current - last)
            anchor2 = ((current - next) * LocalADStar._SMOOTHING_ANCHOR_PCT) + next
            heading2 = angle_or_zero(next - anchor2)

            path_poses.append(Pose2d(anchor1, heading1))
            path_poses.append(Pose2d(anchor2, heading2))

        path_poses.append(Pose2d(
            field_pos_path[-1],
            angle_or_zero(field_pos_path[-1] - field_pos_path[-2])
        ))

        return PathPlannerPath.waypoints_from_poses(path_poses)

    def _find_closest_non_obstacle(self, pos: GridPosition, obstacles: Set[GridPosition]) -> Union[GridPosition, None]:
        """Internal: find closest non obstacle."""
        if pos not in obstacles:
            return pos

        visited = set()
        queue = [p for p in self._get_all_neighbors(pos)]

        while len(queue) > 0:
            check = queue.pop(0)
            if check not in obstacles:
                return check
            visited.add(check)

            for neighbor in self._get_all_neighbors(check):
                if neighbor not in visited and neighbor not in queue:
                    queue.append(neighbor)

        return None

    def _walkable(self, s1: GridPosition, s2: GridPosition, obstacles: Set[GridPosition]) -> bool:
        """Internal: walkable."""
        x0 = s1.x
        y0 = s1.y
        x1 = s2.x
        y1 = s2.y

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x = x0
        y = y0
        n = 1 + dx + dy
        x_inc = 1 if x1 > x0 else -1
        y_inc = 1 if y1 > y0 else -1
        error = dx - dy
        dx *= 2
        dy *= 2

        while n > 0:
            if GridPosition(x, y) in obstacles:
                return False

            if error > 0:
                x += x_inc
                error -= dy
            elif error < 0:
                y += y_inc
                error += dx
            else:
                x += x_inc
                y += y_inc
                error -= dy
                error += dx
                n -= 1

            n -= 1

        return True

    def _reset(self, s_start: GridPosition, s_goal: GridPosition) -> None:
        """Internal: reset."""
        self._g.clear()
        self._rhs.clear()
        self._open.clear()
        self._incons.clear()
        self._closed.clear()

        for x in range(self._nodes_x):
            for y in range(self._nodes_y):
                self._g[GridPosition(x, y)] = float('inf')
                self._rhs[GridPosition(x, y)] = float('inf')

        self._rhs[s_goal] = 0.0

        self._eps = LocalADStar._EPS

        self._open[s_goal] = self._key(s_goal, s_start)

    def _compute_or_improve_path(self, s_start: GridPosition, s_goal: GridPosition, obstacles: Set[GridPosition]) -> None:
        """Internal: compute or improve path."""
        while True:
            sv = self._top_key()

            if sv is None:
                break

            s = sv[0]
            v = sv[1]

            if self._compare_pair(v, self._key(s_start, s_start)) >= 0 and self._rhs[s_start] == self._g[s_start]:
                break

            self._open.pop(s)

            if self._g[s] > self._rhs[s]:
                self._g[s] = self._rhs[s]
                self._closed.add(s)

                for sn in self._get_open_neighbors(s, obstacles):
                    self._update_state(sn, s_start, s_goal, obstacles)
            else:
                self._g[s] = float('inf')
                for sn in self._get_open_neighbors(s, obstacles):
                    self._update_state(sn, s_start, s_goal, obstacles)
                self._update_state(s, s_start, s_goal, obstacles)

    def _update_state(self, s: GridPosition, s_start: GridPosition, s_goal: GridPosition,
                     obstacles: Set[GridPosition]) -> None:
        """Internal: update state."""
        if s != s_goal:
            self._rhs[s] = float('inf')

            for x in self._get_open_neighbors(s, obstacles):
                self._rhs[s] = min(self._rhs[s], self._g[x] + self._cost(s, x, obstacles))

        if s in self._open:
            self._open.pop(s)

        if self._g[s] != self._rhs[s]:
            if s not in self._closed:
                self._open[s] = self._key(s, s_start)
            else:
                self._incons[s] = (0.0, 0.0)

    def _cost(self, s_start: GridPosition, s_goal: GridPosition, obstacles: Set[GridPosition]) -> float:
        """Internal: cost."""
        if self._is_collision(s_start, s_goal, obstacles):
            return float('inf')
        return self._heuristic(s_start, s_goal)

    def _is_collision(self, s_start: GridPosition, s_end: GridPosition, obstacles: Set[GridPosition]) -> bool:
        """Internal: is collision."""
        if s_start in obstacles or s_end in obstacles:
            return True

        if s_start.x != s_end.x and s_start.y != s_end.y:
            if s_end.x - s_start.x == s_start.y - s_end.y:
                s1 = GridPosition(min(s_start.x, s_end.x), min(s_start.y, s_end.y))
                s2 = GridPosition(max(s_start.x, s_end.x), max(s_start.y, s_end.y))
            else:
                s1 = GridPosition(min(s_start.x, s_end.x), max(s_start.y, s_end.y))
                s2 = GridPosition(max(s_start.x, s_end.x), min(s_start.y, s_end.y))
            return s1 in obstacles or s2 in obstacles
        return False

    def _get_open_neighbors(self, s: GridPosition, obstacles: Set[GridPosition]) -> List[GridPosition]:
        """Internal: get open neighbors."""
        ret = []

        for x_move in range(-1, 2):
            for y_move in range(-1, 2):
                s_next = GridPosition(s.x + x_move, s.y + y_move)
                if s_next not in obstacles and 0 <= s_next.x < self._nodes_x and 0 <= s_next.y < self._nodes_y:
                    ret.append(s_next)
        return ret

    def _get_all_neighbors(self, s: GridPosition) -> List[GridPosition]:
        """Internal: get all neighbors."""
        ret = []

        for x_move in range(-1, 2):
            for y_move in range(-1, 2):
                s_next = GridPosition(s.x + x_move, s.y + y_move)
                if 0 <= s_next.x < self._nodes_x and 0 <= s_next.y < self._nodes_y:
                    ret.append(s_next)
        return ret

    def _key(self, s: GridPosition, s_start: GridPosition) -> Tuple[float, float]:
        """Internal: key."""
        if self._g[s] > self._rhs[s]:
            return self._rhs[s] + self._eps * self._heuristic(s_start, s), self._rhs[s]
        else:
            return self._g[s] + self._heuristic(s_start, s), self._g[s]

    def _top_key(self) -> Union[Tuple[GridPosition, Tuple[float, float]], None]:
        """Internal: top key."""
        min_key = None
        for k, v in self._open.items():
            if min_key is None or self._compare_pair(v, self._open[min_key]) < 0:
                min_key = k

        if min_key is None:
            return None

        return min_key, self._open[min_key]

    def _heuristic(self, s_start: GridPosition, s_goal: GridPosition) -> float:
        """Internal: heuristic."""
        return math.hypot(s_goal.x - s_start.x, s_goal.y - s_start.y)

    def _compare_pair(self, a: Tuple[float, float], b: Tuple[float, float]) -> int:
        """Internal: compare pair."""
        if a[0] == b[0]:
            if a[1] == b[1]:
                return 0
            else:
                return -1 if a[1] < b[1] else 1
        else:
            return -1 if a[0] < b[0] else 1

    def _get_grid_pos(self, pos: Translation2d) -> GridPosition:
        """Internal: get grid pos."""
        x = math.floor(pos.x / self._node_size)
        y = math.floor(pos.y / self._node_size)

        return GridPosition(x, y)

    def _grid_pos_to_translation2d(self, pos: GridPosition) -> Translation2d:
        """Internal: grid pos to translation2d."""
        return Translation2d((pos.x * self._node_size) + (self._node_size / 2.0),
                             (pos.y * self._node_size) + (self._node_size / 2.0))
