"""Orientation classes: 4, 8 or 16 equal sectors, centred on the main directions."""

CLASS_NAMES = {
    4: ("leaving", "moving_left", "approaching", "moving_right"),
    8: (
        "leaving", "leaving_left", "moving_left", "approaching_left",
        "approaching", "approaching_right", "moving_right", "leaving_right",
    ),
    16: tuple(f"yaw_{index * 22.5:05.1f}" for index in range(16)),
}


def yaw_to_label(yaw_deg, class_count=4):
    """Map a yaw angle in degrees to the name of its orientation class."""
    sector = 360 / class_count
    return CLASS_NAMES[class_count][int((yaw_deg + sector / 2) // sector) % class_count]
