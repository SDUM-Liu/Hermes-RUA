"""Piper-Craft USB identity routines. See licenses/Piper-Craft.txt."""

from pathlib import Path


def usb_identity(port):
    path = Path(port)
    for parent in (path, *path.parents):
        serial = parent / "serial"
        if serial.is_file():
            return serial.read_text().strip()
    for device in Path("/sys/bus/usb/devices").glob("*"):
        try:
            key = "-".join(
                (device / field).read_text().strip()
                for field in ("busnum", "devpath", "devnum")
            )
            if key == port:
                return (device / "serial").read_text().strip()
        except OSError:
            continue
    return None


def color_node(
    serial, video_root=Path("/sys/class/video4linux"), dev_root=Path("/dev")
):
    """D435 color interface only; never open its depth/metadata interfaces."""
    matches = []
    for node in video_root.glob("video*"):
        try:
            interface = (node / "device").resolve()
            if (
                usb_identity(str(interface)) == serial
                and (interface / "bInterfaceNumber").read_text().strip() == "03"
                and (node / "index").read_text().strip() == "0"
            ):
                matches.append(dev_root / node.name)
        except OSError:
            continue
    if len(matches) != 1:
        raise RuntimeError("expected exactly one wrist color node for USB " + serial)
    return matches[0]
