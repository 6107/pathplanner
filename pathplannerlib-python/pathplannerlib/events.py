from collections.abc import Callable
from typing import TYPE_CHECKING

from commands2 import Command, CommandScheduler, Subsystem, cmd
from commands2.button import Trigger
from wpilib import EventLoop

if TYPE_CHECKING:
    from .path import PathPlannerPath
    from .trajectory import PathPlannerTrajectory


class Event:
    """Base class for events that occur at a time in a trajectory."""

    _timestamp: float

    def __init__(self, timestamp: float):
        """
        Create a new event

        :param timestamp: The trajectory timestamp this event should be handled at
        """
        self._timestamp = timestamp

    def get_timestamp(self) -> float:
        """Get the event timestamp in seconds."""
        return self._timestamp

    def set_timestamp(self, timestamp: float):
        """
        Set the event timestamp.

        :param timestamp: Timestamp in seconds
        """
        self._timestamp = timestamp

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        raise NotImplementedError

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        raise NotImplementedError

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        raise NotImplementedError


class EventScheduler:
    """Schedules and cancels commands and triggers for trajectory events."""

    _event_commands: dict
    _upcoming_events: list[Event]

    _event_loop: EventLoop = EventLoop()

    def __init__(self):
        """
        Create a new EventScheduler
        """
        self._event_commands = {}
        self._upcoming_events = []

    def initialize(self, trajectory: PathPlannerTrajectory) -> None:
        """
        Initialize the EventScheduler for the given trajectory. This should be called from the initialize
        method of the command running this scheduler.

        :param trajectory: The trajectory this scheduler should handle events for
        """
        self._event_commands.clear()
        self._upcoming_events.clear()

        self._upcoming_events = [e for e in trajectory.get_events()]

    def execute(self, time: float) -> None:
        """
        Run the scheduler. This should be called from the execute method of the command running this scheduler.

        :param time: The current time along the trajectory
        """
        # Check for events that should be handled this loop
        while len(self._upcoming_events) > 0 and time >= self._upcoming_events[0].get_timestamp():
            self._upcoming_events.pop(0).handle_event(self)

        # Run currently running commands
        for command in self._event_commands:
            if not self._event_commands[command]:
                continue

            command.execute()

            if command.is_finished():
                command.end(False)
                self._event_commands[command] = False

        EventScheduler._event_loop.poll()

    def end(self) -> None:
        """
        End commands currently being run by this scheduler. This should be called from the end method of
        the command running this scheduler.
        """
        # Cancel all currently running commands
        for command in self._event_commands:
            if self._event_commands[command]:
                command.end(True)

        # Cancel any unhandled events
        for event in self._upcoming_events:
            event.cancel_event(self)

        self._event_commands.clear()
        self._upcoming_events.clear()

    @staticmethod
    def get_scheduler_requirements(path: PathPlannerPath) -> set[Subsystem]:
        """
        Get the event requirements for the given path

        :param path: The path to get all requirements for
        :return: Set of event requirements for the given path
        """
        all_reqs = set()

        for m in path.get_event_markers():
            if m.command is not None:
                all_reqs.update(m.command.get_requirements())

        return all_reqs

    @staticmethod
    def get_event_loop() -> EventLoop:
        """
        Get the shared event loop used by event triggers.

        :return: The EventLoop
        """
        return EventScheduler._event_loop

    def schedule_command(self, command: Command) -> None:
        """
        Schedule a command on this scheduler. This will cancel other commands that share requirements
        with the given command. Do not call this.

        :param command: The command to schedule
        """
        # Check for commands that should be cancelled by this command
        for cmd in self._event_commands:
            if not self._event_commands[cmd]:
                continue

            for req in command.get_requirements():
                if req in cmd.get_requirements():
                    self.cancel_command(cmd)

        command.initialize()
        self._event_commands[command] = True

    def cancel_command(self, command: Command) -> None:
        """
        Cancel a command on this scheduler. Do not call this.

        :param command: The command to cancel
        """
        if command not in self._event_commands or not self._event_commands[command]:
            # Command is not currently running
            return

        command.end(True)
        self._event_commands[command] = False


class EventTrigger(Trigger):
    """Trigger that is active while a named PathPlanner event is active."""

    _event_conditions: dict[str, bool] = {}

    def __init__(self, name: str, event_loop: EventLoop = None):
        """Create a new instance."""
        super().__init__(
            event_loop if event_loop is not None else EventScheduler.get_event_loop(), EventTrigger.poll_condition(name)
        )

    @staticmethod
    def set_condition(name: str, value: bool) -> None:
        """
        Set the active state of a named event trigger.

        :param name: Event name
        :param value: Whether the event is active
        """
        EventTrigger._event_conditions[name] = value

    @staticmethod
    def poll_condition(name: str) -> Callable[[], bool]:
        # Ensure there is a condition in the map for this name
        """
        Get a supplier for the named condition.

        :param name: Condition name
        :return: Callable returning the condition value
        """
        if name not in EventTrigger._event_conditions:
            EventTrigger.set_condition(name, False)

        return lambda: EventTrigger._event_conditions[name]


class PointTowardsZoneTrigger(Trigger):
    """Trigger that is active while the robot is within a named point towards zone."""

    _zone_conditions: dict[str, bool] = {}

    def __init__(self, name: str, event_loop: EventLoop = None):
        """Create a new instance."""
        super().__init__(
            event_loop if event_loop is not None else EventScheduler.get_event_loop(),
            PointTowardsZoneTrigger.poll_condition(name),
        )

    @staticmethod
    def set_within_zone(name: str, within_zone: bool) -> None:
        """
        Set whether the robot is within a named zone.

        :param name: Zone name
        :param within_zone: True if within the zone
        """
        PointTowardsZoneTrigger._zone_conditions[name] = within_zone

    @staticmethod
    def poll_condition(name: str) -> Callable[[], bool]:
        # Ensure there is a condition in the map for this name
        """
        Get a supplier for the named condition.

        :param name: Condition name
        :return: Callable returning the condition value
        """
        if name not in PointTowardsZoneTrigger._zone_conditions:
            PointTowardsZoneTrigger.set_within_zone(name, False)

        return lambda: PointTowardsZoneTrigger._zone_conditions[name]


class ScheduleCommandEvent(Event):
    """Event that schedules a command."""

    _command: Command

    def __init__(self, timestamp: float, command: Command):
        """
        Create an event to schedule a command

        :param timestamp: The trajectory timestamp for this event
        :param command: The command to schedule
        """
        super().__init__(timestamp)
        self._command = command

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        event_scheduler.schedule_command(self._command)

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        # Do nothing
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        return ScheduleCommandEvent(timestamp, self._command)


class CancelCommandEvent(Event):
    """Event that cancels a command."""

    _command: Command

    def __init__(self, timestamp: float, command: Command):
        """
        Create an event to cancel a command

        :param timestamp: The trajectory timestamp for this event
        :param command: The command to cancel
        """
        super().__init__(timestamp)
        self._command = command

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        event_scheduler.cancel_command(self._command)

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        # Do nothing
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        return CancelCommandEvent(timestamp, self._command)


class TriggerEvent(Event):
    """Event that sets a named event trigger condition."""

    _name: str
    _active: bool

    def __init__(self, timestamp: float, name: str, active: bool):
        """
        Create an event to control an event trigger

        :param timestamp: The trajectory timestamp for this event
        :param name: The name of the trigger to control
        :param active: Should the trigger be activated by this event
        """
        super().__init__(timestamp)
        self._name = name
        self._active = active

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        EventTrigger.set_condition(self._name, self._active)

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        if not self._active:
            EventTrigger.set_condition(self._name, False)

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        return TriggerEvent(timestamp, self._name, self._active)


class PointTowardsZoneEvent(Event):
    """Event that sets a point towards zone condition."""

    _name: str
    _active: bool

    def __init__(self, timestamp: float, name: str, active: bool):
        """
        Create an event to control a point towards zone trigger

        :param timestamp: The trajectory timestamp for this event
        :param name: The name of the zone
        :param active: Should the trigger be activated by this event
        """
        super().__init__(timestamp)
        self._name = name
        self._active = active

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        PointTowardsZoneTrigger.set_within_zone(self._name, self._active)

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        if not self._active:
            PointTowardsZoneTrigger.set_within_zone(self._name, False)

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        return PointTowardsZoneEvent(timestamp, self._name, self._active)


class OneShotTriggerEvent(Event):
    """Event that briefly activates a named event trigger."""

    _name: str
    _reset_command: Command

    def __init__(self, timestamp: float, name: str):
        """
        Create an event for activating a trigger, then deactivating it the next loop

        :param timestamp: The trajectory timestamp for this event
        :param name: The name of the trigger to control
        """
        super().__init__(timestamp)
        self._name = name
        self._reset_command = (
            cmd.wait_seconds(0)
            .and_then(cmd.run_once(lambda: EventTrigger.set_condition(self._name, False)))
            .ignoring_disable(True)
        )

    def handle_event(self, event_scheduler: EventScheduler) -> None:
        """
        Run this event.

        :param event_scheduler: The event loop/controller handling the event
        """
        EventTrigger.set_condition(self._name, True)
        # We schedule this command with the main command scheduler so that it is guaranteed to be run
        # in its entirety, since the EventScheduler could cancel this command before it finishes
        CommandScheduler.get_instance().schedule(self._reset_command)

    def cancel_event(self, event_scheduler: EventScheduler) -> None:
        # Do nothing
        """
        Cancel this event.

        :param event_scheduler: The event loop/controller handling the event
        """

    def copy_with_time(self, timestamp: float) -> Event:
        """
        Return a copy of this event at a new time.

        :param timestamp: The new timestamp in seconds
        """
        return OneShotTriggerEvent(timestamp, self._name)
