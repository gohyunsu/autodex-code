#!/usr/bin/env python3
"""Build the xArm6 + Robotiq 2F-85 cuRobo assets from tracked source assets."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "autodex/planner/src/curobo/content"
ASSETS = CONTENT / "assets/robot"
CONFIGS = CONTENT / "configs/robot"
XARM_URDF = ASSETS / "inspire_description/xarm_inspire.urdf"
ROBOTIQ_URDF = (
    ASSETS / "fr3_robotiq_2f85_description/fr3_robotiq_2f85.urdf")
OUT_DIR = ASSETS / "xarm_robotiq_2f85_description"
OUT_URDF = OUT_DIR / "xarm_robotiq_2f85.urdf"
OUT_CONFIG = CONFIGS / "xarm_robotiq_2f85.yml"
OUT_SPHERES = CONFIGS / "spheres/xarm_robotiq_2f85.yml"

ARM_LINKS = ["link_base", "link1", "link2", "link3", "link4", "link5", "link6"]
ARM_URDF_LINKS = {"world", *ARM_LINKS}
ARM_JOINTS = {"world_joint", *(f"joint{i}" for i in range(1, 7))}
GRIPPER_LINKS = [
    "robotiq_85_base_link",
    "robotiq_85_left_knuckle_link",
    "robotiq_85_right_knuckle_link",
    "robotiq_85_left_finger_link",
    "robotiq_85_right_finger_link",
    "robotiq_85_left_inner_knuckle_link",
    "robotiq_85_right_inner_knuckle_link",
    "robotiq_85_left_finger_tip_link",
    "robotiq_85_right_finger_tip_link",
]
GRIPPER_JOINTS = {
    "robotiq_85_left_knuckle_joint",
    "robotiq_85_right_knuckle_joint",
    "robotiq_85_left_finger_joint",
    "robotiq_85_right_finger_joint",
    "robotiq_85_left_inner_knuckle_joint",
    "robotiq_85_right_inner_knuckle_joint",
    "robotiq_85_left_finger_tip_joint",
    "robotiq_85_right_finger_tip_joint",
}


def _named(element: ET.Element, tag: str, names: set[str]):
    return element.tag == tag and element.attrib.get("name") in names


def _rewrite_meshes(element: ET.Element, prefix: str, replacement: str) -> None:
    for mesh in element.iter("mesh"):
        name = mesh.attrib.get("filename", "")
        if name.startswith(prefix):
            mesh.set("filename", replacement + name[len(prefix):])


def build_urdf() -> None:
    xarm = ET.parse(XARM_URDF).getroot()
    robotiq = ET.parse(ROBOTIQ_URDF).getroot()
    combined = ET.Element("robot", {"name": "xarm6_robotiq_2f85"})
    for child in xarm:
        if child.tag == "material" or _named(child, "link", ARM_URDF_LINKS) or (
                _named(child, "joint", ARM_JOINTS)):
            copied = deepcopy(child)
            _rewrite_meshes(copied, "xarm/", "../inspire_description/xarm/")
            combined.append(copied)
    for child in robotiq:
        if (_named(child, "link", set(GRIPPER_LINKS)) or
                _named(child, "joint", GRIPPER_JOINTS)):
            copied = deepcopy(child)
            _rewrite_meshes(
                copied, "./meshes/",
                "../fr3_robotiq_2f85_description/meshes/")
            combined.append(copied)
    mount = ET.SubElement(
        combined, "joint",
        {"name": "xarm_robotiq_mount_joint", "type": "fixed"})
    ET.SubElement(mount, "parent", {"link": "link6"})
    ET.SubElement(mount, "child", {"link": "robotiq_85_base_link"})
    ET.SubElement(mount, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ET.indent(combined, space="  ")
    ET.ElementTree(combined).write(
        OUT_URDF, encoding="utf-8", xml_declaration=True)


def build_spheres() -> None:
    xarm = yaml.safe_load(
        (CONFIGS / "spheres/xarm_inspire.yml").read_text())
    robotiq = yaml.safe_load(
        (CONFIGS / "spheres/fr3_robotiq_2f85.yml").read_text())
    merged = {}
    for name in ARM_LINKS:
        merged[name] = deepcopy(xarm["collision_spheres"][name])
    for name in GRIPPER_LINKS:
        merged[name] = deepcopy(robotiq["collision_spheres"][name])
    OUT_SPHERES.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPHERES.write_text(
        yaml.safe_dump({"collision_spheres": merged}, sort_keys=False))


def build_config() -> None:
    source = yaml.safe_load(
        (CONFIGS / "xarm_inspire.yml").read_text())
    cfg = source["robot_cfg"]
    kin = cfg["kinematics"]
    all_links = ARM_LINKS + GRIPPER_LINKS
    kin["urdf_path"] = (
        "robot/xarm_robotiq_2f85_description/xarm_robotiq_2f85.urdf")
    kin["asset_root_path"] = "robot/xarm_robotiq_2f85_description"
    kin["base_link"] = "link_base"
    kin["ee_link"] = "robotiq_85_base_link"
    kin["link_names"] = all_links
    kin["collision_link_names"] = all_links
    kin["mesh_link_names"] = all_links
    kin["collision_spheres"] = "spheres/xarm_robotiq_2f85.yml"
    ignore = {
        "link_base": ["link1"],
        "link1": ["link2"],
        "link2": ["link3"],
        "link3": ["link4"],
        "link4": ["link5"],
        "link5": ["link6"],
        "link6": GRIPPER_LINKS.copy(),
    }
    for index, name in enumerate(GRIPPER_LINKS):
        ignore[name] = [
            other for other in GRIPPER_LINKS[index + 1:]]
    kin["self_collision_ignore"] = ignore
    kin["self_collision_buffer"] = {name: 0.0 for name in all_links}
    cspace = kin["cspace"]
    cspace["joint_names"] = [
        *(f"joint{i}" for i in range(1, 7)),
        "robotiq_85_left_knuckle_joint",
    ]
    cspace["retract_config"] = [
        -0.21991149, -0.20245819, -1.13620934,
        2.33175988, 0.31939525, 2.36492114, 0.0,
    ]
    cspace["cspace_distance_weight"] = [1.0] * 6 + [0.2]
    cspace["null_space_weight"] = [0.0] * 7
    OUT_CONFIG.write_text(
        yaml.safe_dump({"robot_cfg": cfg}, sort_keys=False))


def main() -> int:
    build_urdf()
    build_spheres()
    build_config()
    print(OUT_URDF)
    print(OUT_CONFIG)
    print(OUT_SPHERES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
