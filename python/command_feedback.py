"""Reads from the robot's answer to a command which parts of the robot have stopped following it."""

# The kinds of command that main.py streams. Each reports for itself, and so does the part it was sent to.
COMMANDS = {
    "torso": ("cartesian_impedance_control_command", "cartesian_command"),
    "right_arm": ("cartesian_impedance_control_command", "cartesian_command"),
    "left_arm": ("cartesian_impedance_control_command", "cartesian_command"),
    "body": ("cartesian_impedance_control_command", "body_component_based_command"),
    "head": ("joint_position_command",),
    "mobility": ("se2_velocity_command",),
}
BODY_PARTS = frozenset({"torso", "right_arm", "left_arm"})
ALL_PARTS = BODY_PARTS | {"head", "mobility"}


def finished_parts(feedback) -> frozenset:
    """Parts out of ALL_PARTS that ignore every further target of this stream.

    The robot ends the command of a single part, for example when it finds no joint motion towards the target,
    and the stream goes on for the others without an error.
    """
    command = feedback.component_based_command
    if feedback.command_header.finished or command.command_header.finished or feedback.status.name == "Finished":
        return ALL_PARTS
    parts = {name for name in ("head", "mobility") if _is_finished(getattr(command, f"{name}_command"), name)}
    if _is_finished(command.body_command, "body"):
        return BODY_PARTS | parts
    body = command.body_command.body_component_based_command
    return frozenset(parts | {name for name in BODY_PARTS if _is_finished(getattr(body, f"{name}_command"), name)})


def _is_finished(part, name: str) -> bool:
    return part.command_header.finished or any(getattr(part, kind).command_header.finished for kind in COMMANDS[name])
