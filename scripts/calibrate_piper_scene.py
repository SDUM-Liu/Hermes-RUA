"""Build a clean dual-PiPER tabletop from the robot URDF and camera calibration."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from embodied.geometry import base_from_top_optical

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "embodied/scenes/jszx2_piper"


def numbers(values):
    return " ".join(format(float(x), ".16g") for x in values)


def pose(transform):
    q = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return {"pos": numbers(transform[:3, 3]), "quat": numbers(q[[3, 0, 1, 2]])}


def origin(node):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler(
        "xyz", np.fromstring(node.get("rpy"), sep=" ")
    ).as_matrix()
    transform[:3, 3] = np.fromstring(node.get("xyz"), sep=" ")
    return transform


def camera(parent, role, optical, profile):
    w, h = profile["image_size"]
    k = np.array(profile["camera_matrix"])
    ET.SubElement(
        parent,
        "camera",
        name=role,
        **pose(optical @ np.diag([1, -1, -1, 1])),
        resolution=f"{w} {h}",
        sensorsize=numbers([w * 1e-5, h * 1e-5]),
        focalpixel=numbers([k[0, 0], k[1, 1]]),
        principalpixel=numbers([(w - 1) / 2 - k[0, 2], k[1, 2] - (h - 1) / 2]),
    )


def add_arm(world, actuators, urdf, arm, base, tcp, profile):
    links = {link.get("name"): link for link in urdf.findall("link")}

    def add_link(name, body):
        link = links[name]
        visual = link.find("visual")
        # This PiPER URDF uses the same mesh and origin for visuals and collision.
        collision = link.find("collision")
        if (
            collision.find("geometry/mesh").attrib
            != visual.find("geometry/mesh").attrib
            or collision.find("origin").attrib != visual.find("origin").attrib
        ):
            raise ValueError(
                "Distinct collision mesh needs explicit conversion: " + name
            )
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=name,
            name=arm + "_" + name + "_mesh",
            rgba=visual.find("material/color").get("rgba"),
            **pose(origin(visual.find("origin"))),
        )
        if name != "base_link":
            props = link.find("inertial")
            center = origin(props.find("origin"))
            inertia = props.find("inertia")
            tensor = np.array(
                [
                    [float(inertia.get("i" + "".join(sorted((a, b))))) for b in "xyz"]
                    for a in "xyz"
                ]
            )
            tensor = center[:3, :3] @ tensor @ center[:3, :3].T
            ET.SubElement(
                body,
                "inertial",
                mass=props.find("mass").get("value"),
                pos=numbers(center[:3, 3]),
                fullinertia=numbers(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
            )
        if name == "link6":
            ET.SubElement(
                body, "site", name=arm + "_tcp", size=".003", group="4", **pose(tcp)
            )
            camera(
                body,
                arm + "_wrist",
                np.array(profile["historical_hand_eye"]["T_sdk_ee_from_optical"]),
                profile,
            )
        for joint in urdf.findall("joint"):
            if joint.find("parent").get("link") != name:
                continue
            child_name = joint.find("child").get("link")
            child = ET.SubElement(
                body,
                "body",
                name=arm + "_" + child_name,
                gravcomp="1",
                **pose(origin(joint.find("origin"))),
            )
            if joint.get("type") != "fixed":
                label = arm + "_" + joint.get("name")
                kind = {"revolute": "hinge", "prismatic": "slide"}[joint.get("type")]
                limits = joint.find("limit")
                bounds = limits.get("lower") + " " + limits.get("upper")
                ET.SubElement(
                    child,
                    "joint",
                    name=label,
                    type=kind,
                    axis=joint.find("axis").get("xyz"),
                    range=bounds,
                    damping="2" if kind == "hinge" else "7",
                    armature=".015",
                )
                effort = float(limits.get("effort"))
                ET.SubElement(
                    actuators,
                    "position",
                    name=label,
                    joint=label,
                    ctrlrange=bounds,
                    kp="120" if kind == "hinge" else "500",
                    forcerange=numbers([-effort, effort]),
                )
            add_link(child_name, child)

    add_link(
        "base_link", ET.SubElement(world, "body", name=arm + "_base_link", **pose(base))
    )


def main():
    layout = json.loads((SCENE / "layout.json").read_bytes())
    site = json.loads((ROOT / "config/jszx2.json").read_bytes())
    cameras = json.loads((ROOT / "config" / site["calibration"]).read_bytes())
    top = cameras["top"]["right_base_projection"]
    rig = json.loads((SCENE / "right_base_in_left_base.json").read_bytes())
    left_from_right = np.eye(4)
    left_from_right[:3, :3] = Rotation.from_quat(
        np.roll(rig["rotation_wxyz"], -1)
    ).as_matrix()
    left_from_right[:3, 3] = rig["translation"]
    urdf = ET.parse(SCENE / "urdf/piper_description.urdf")
    root = ET.Element("mujoco", model="jszx2_calibrated_piper")
    ET.SubElement(
        root, "compiler", angle="radian", autolimits="true", balanceinertia="true"
    )
    ET.SubElement(root, "option", timestep=".002", integrator="implicit")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "global",
        offwidth="640",
        offheight="480",
        azimuth="142",
        elevation="-25",
    )
    ET.SubElement(visual, "headlight", ambient=".33 .33 .33", diffuse=".55 .55 .55")
    ET.SubElement(root, "statistic", center=".18 .31 .11", extent="1.35")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".17 .22 .26",
        rgb2=".36 .41 .44",
        width="256",
        height="1536",
    )
    for link in urdf.findall("link"):
        filename = Path(link.find("visual/geometry/mesh").get("filename")).name
        ET.SubElement(assets, "mesh", name=link.get("name"), file="meshes/" + filename)
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="1 0 2", dir="-.4 .14 -1", diffuse=".7 .7 .7")
    dx, dy = layout["table_size_xy_m"]
    thick = layout["table_thickness_m"]
    ET.SubElement(
        world,
        "geom",
        name="worktop",
        type="box",
        size=numbers([dx / 2, dy / 2, thick / 2]),
        pos=numbers([*layout["table_center_xy_m"], top["table_height_m"] - thick / 2]),
        rgba=".55 .61 .62 1",
        friction=".7 .01 .001",
    )
    camera(world, "top", base_from_top_optical(top), cameras["top"])
    eye = np.array([1.67, -0.84, 1.16])
    forward = np.array([0.26, 0.31, 0.07]) - eye
    right = np.cross(forward, [0, 0, 1])
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos=numbers(eye),
        xyaxes=numbers([*right, *np.cross(right, forward)]),
        fovy="43",
    )
    actuators = ET.SubElement(root, "actuator")
    rest = []
    for arm, base in (("left", np.linalg.inv(left_from_right)), ("right", np.eye(4))):
        add_arm(
            world,
            actuators,
            urdf,
            arm,
            base,
            np.array(site["transforms"][arm]),
            cameras[arm + "_wrist"],
        )
        half = layout["initial_gripper_width_m"] / 2
        rest.extend([*layout["initial_joint_angles_rad"][arm], half, -half])
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="ready",
        qpos=numbers(rest),
        ctrl=numbers(rest),
    )
    ET.SubElement(
        ET.SubElement(root, "custom"),
        "text",
        name="camera_profiles",
        data=json.dumps(cameras, separators=(",", ":")),
    )
    tree = ET.ElementTree(root)
    ET.indent(tree)
    tree.write(SCENE / "scene.xml", encoding="utf-8")


if __name__ == "__main__":
    main()
