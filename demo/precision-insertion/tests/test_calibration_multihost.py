from dataclasses import dataclass

import pytest

from calibration.monitor import _preview_order
from calibration.multihost import (
    extend_calibration_launch,
    parse_capture_endpoint,
)


@dataclass(frozen=True)
class _Launch:
    pc_list: tuple
    capture_ips: tuple
    camera_ids: set
    board_fit_camera_ids: tuple


def _launch():
    return _Launch(
        pc_list=("capture4",),
        capture_ips=("147.46.219.136",),
        camera_ids={"26053248", "25322639", "25305462", "25322642"},
        board_fit_camera_ids=(
            "26053248", "25322639", "25305462", "25322642"),
    )


def test_parse_capture_endpoint():
    assert parse_capture_endpoint("capturenew=147.46.15.147") == (
        "capturenew", "147.46.15.147")
    with pytest.raises(ValueError, match="NAME=IP"):
        parse_capture_endpoint("capturenew")


def test_calibration_launch_adds_second_host_and_fifth_camera():
    launch = extend_calibration_launch(
        _launch(), endpoints=("capturenew=147.46.15.147",),
        camera_ids=("25305465",))
    assert launch.pc_list == ("capture4", "capturenew")
    assert launch.capture_ips == ("147.46.219.136", "147.46.15.147")
    assert launch.camera_ids == {
        "26053248", "25322639", "25305462", "25322642", "25305465"}
    assert launch.board_fit_camera_ids[-1] == "25305465"


def test_calibration_launch_requires_endpoint_and_camera_together():
    with pytest.raises(ValueError, match="both required"):
        extend_calibration_launch(
            _launch(), endpoints=("capturenew=147.46.15.147",))


def test_five_view_preview_keeps_capture4_order_then_extra():
    images = {serial: object() for serial in (
        "25305465", "25322642", "25305462", "25322639", "26053248")}
    assert _preview_order(images) == (
        "26053248", "25322639", "25305462", "25322642", "25305465")
