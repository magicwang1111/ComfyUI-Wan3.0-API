from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

import wan3_api
from wan3_api import config, happywan_nodes
from wan3_api.happywan import HappyWanClient, HappyWanRequest, build_payload, validate, video_result
from wan3_api.models import UploadedObject

WS = "https://ws-test.cn-beijing.maas.aliyuncs.com/api/v1"
GEN = WS + "/services/aigc/video-generation/video-synthesis"
CFG = {"provider": "opc", "bailian_api_key": "test-secret", "bailian_base_url": WS}


def request(**kwargs):
    return replace(HappyWanRequest("demo", "720P", "16:9", 5, "session"), **kwargs)


def info(category, usage, url="https://host/x"):
    return {"Type": "Url", "Category": category, "Url": url, "Usage": usage}


def response(body, status=200):
    result = mock.Mock(status_code=status)
    result.json.return_value = body
    return result


class FakeVideo:
    def __init__(self, duration):
        self.duration = duration

    def get_duration(self):
        return self.duration

    def save_to(self, path):
        with open(path, "wb") as handle:
            handle.write(b"mp4")


def test_text_payload_omits_wan3_only_fields():
    payload = build_payload(request(duration=45, ratio="21:9"))
    assert payload == {
        "model": "happywan-preview",
        "input": {"prompt": "demo"},
        "parameters": {"reference_task_type": "auto", "resolution": "720P", "ratio": "21:9",
                       "duration": 45, "audio": True, "watermark": False},
    }
    assert build_payload(request(return_last_frame=True))["parameters"]["return_last_frame"] is True


def test_media_order_and_types():
    files = [info("Image", "Reference", "https://h/1.jpg"), info("Video", "Reference", "https://h/v.mp4"),
             info("Audio", "Reference", "https://h/a.wav")]
    payload = build_payload(request(reference_task_type="reference", file_infos=files))
    assert payload["input"]["media"] == [
        {"type": "reference_image", "url": "https://h/1.jpg"},
        {"type": "reference_video", "url": "https://h/v.mp4"},
        {"type": "reference_audio", "url": "https://h/a.wav"},
    ]


@pytest.mark.parametrize("kwargs, categories, message", [
    ({"duration": 46}, [], "duration"),
    ({"ratio": "2:1"}, [], "ratio"),
    ({"prompt": ""}, [], "prompt or media"),
    ({"reference_task_type": "reference"}, [], "auto"),
    ({"reference_task_type": "reference"}, [("Image", "FirstFrame")], "auto"),
    ({}, [("Image", "FirstFrame"), ("Image", "Reference")], "cannot be mixed"),
    ({}, [("Image", "Reference")] * 51, "at most 50"),
    ({}, [("Video", "Reference")] * 11, "at most 10"),
    ({"reference_task_type": "edit", "ratio": "adaptive", "duration": -1}, [("Image", "Reference")], "reference video"),
    ({"reference_task_type": "edit", "ratio": "16:9", "duration": -1}, [("Video", "Reference")], "ratio adaptive"),
    ({"reference_task_type": "edit", "ratio": "adaptive", "duration": 5}, [("Video", "Reference")], "duration -1"),
    ({"reference_task_type": "extend", "ratio": "16:9"}, [("Video", "Reference")], "ratio adaptive"),
    ({}, [("File", "Reference")], "Unsupported"),
])
def test_validation(kwargs, categories, message):
    with pytest.raises(ValueError, match=message):
        validate(request(**kwargs), categories)


def test_valid_combinations():
    validate(request(), [("Image", "LastFrame")])  # last frame alone is allowed
    validate(request(reference_task_type="extend", ratio="adaptive", duration=10), [("Video", "Reference")])
    validate(request(reference_task_type="edit", ratio="adaptive", duration=-1, prompt=""),
             [("Video", "Reference"), ("Image", "Reference"), ("Audio", "Reference")])


def test_result_and_missing_url():
    detail = {"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4", "last_frame_url": "https://h/l.jpg"}}
    result = video_result(detail, "t")
    assert (result.video_url, result.last_frame_url, result.status) == ("https://h/v.mp4", "https://h/l.jpg", "SUCCEEDED")
    with pytest.raises(Exception, match="no video_url"):
        video_result({"output": {"task_status": "SUCCEEDED"}}, "t")


def test_nodes_registered():
    names = set(wan3_api.NODE_CLASS_MAPPINGS)
    assert {"HappyWan Preview Text To Video", "HappyWan Preview Frame To Video",
            "HappyWan Preview Reference To Video", "HappyWan Preview Query Task",
            "Wan 3.0 API Reference To Video"} <= names


def test_text_node_uses_bailian_regardless_of_provider():
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4"}}),
        ]) as http,
    ):
        result = happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2, True, False)
    assert result == ("https://h/v.mp4", "t-1", "")
    first = http.call_args_list[0]
    assert first.args == ("POST", GEN)
    assert first.kwargs["json"]["model"] == "happywan-preview"
    assert "seed" not in first.kwargs["json"]["parameters"]
    assert first.kwargs["headers"]["X-DashScope-Async"] == "enable"


def test_reference_node_uploads_and_cleans_up():
    image = np.zeros((1, 256, 256, 3), dtype=np.float32)
    oss = mock.MagicMock()
    oss.__enter__.return_value = oss
    oss.upload.side_effect = [UploadedObject(f"tmp/{i}", f"https://h/{i}") for i in range(3)]
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch.object(happywan_nodes, "load_oss_config",
                          return_value=config.OssConfig("host", "id", "secret", "bucket", "tmp", 86400, True)),
        mock.patch.object(happywan_nodes, "OssClient", return_value=oss),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-2", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4",
                                 "last_frame_url": "https://h/l.jpg"}}),
        ]) as http,
    ):
        result = happywan_nodes.HappyWanReferenceToVideo().generate(
            "图1和图2在视频1的场景里", "reference", "720P", "adaptive", 20, True, True,
            image_02=image, image_01=image, video_01=FakeVideo(30),
        )
    assert result == ("https://h/v.mp4", "t-2", "https://h/l.jpg")
    payload = http.call_args_list[0].kwargs["json"]
    assert [item["type"] for item in payload["input"]["media"]] == ["reference_image", "reference_image", "reference_video"]
    assert payload["parameters"]["return_last_frame"] is True
    assert oss.delete.call_count == 3


def test_reference_node_rejects_long_video_total():
    with pytest.raises(ValueError, match="total duration"):
        happywan_nodes.HappyWanReferenceToVideo().generate(
            "x", "reference", "720P", "adaptive", 5, video_01=FakeVideo(30), video_02=FakeVideo(20))


def test_query_node():
    detail = {"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4", "last_frame_url": "https://h/l.jpg"}}
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch.object(HappyWanClient, "describe_task", return_value=detail),
    ):
        assert happywan_nodes.HappyWanQueryTask().query("t-1", False)[:3] == ("SUCCEEDED", "https://h/v.mp4", "https://h/l.jpg")


def test_dynamic_inputs_schema():
    optional = happywan_nodes.HappyWanReferenceToVideo.INPUT_TYPES()["optional"]
    assert dict(optional) == {}  # the front end adds sockets
    assert optional["image_01"] == ("IMAGE", {"lazy": True})
    assert optional["video_10"] == ("VIDEO",) and optional["audio_10"] == ("AUDIO",)
    assert "image_50" in optional and "image_51" not in optional and "video_11" not in optional
    assert "reference_images" not in optional and "image_1" not in optional


def test_dynamic_inputs_keep_socket_order():
    kwargs = {"image_10": "j", "image_02": "b", "video_01": "v", "image_01": "a"}
    assert [name for _, name, _ in happywan_nodes._dynamic_inputs(kwargs, "image")] == ["image_01", "image_02", "image_10"]


def test_one_image_per_socket():
    batch = np.zeros((2, 256, 256, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="At most 1"):
        happywan_nodes.HappyWanReferenceToVideo().generate("x", "reference", "720P", "adaptive", 5, image_01=batch)
