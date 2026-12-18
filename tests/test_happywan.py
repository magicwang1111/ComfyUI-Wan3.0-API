import json
from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

import wan3_api
from wan3_api import config, happywan_nodes
from wan3_api.bailian import BailianError
from wan3_api.happywan import HappyWanClient, HappyWanRequest, build_payload, validate, video_result
from wan3_api.models import MediaBlob, TaskSubmission, UploadedObject, VideoResult

WS = "https://ws-test.cn-beijing.maas.aliyuncs.com/api/v1"
GEN = WS + "/services/aigc/video-generation/video-synthesis"
CFG = {"provider": "bailian", "bailian_api_key": "test-secret", "bailian_base_url": WS}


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


@pytest.mark.parametrize("model", ["happywan", "happywan-prime"])
def test_generation_sends_data_inspection_header(model):
    accepted = response({"output": {"task_id": "t"}})
    with HappyWanClient(config.load_bailian_config(CFG)) as client, \
         mock.patch.object(client.session, "send", return_value=accepted) as send:
        client.create_video(request(model=model))

    prepared = send.call_args.args[0]
    assert (prepared.method, prepared.url) == ("POST", GEN)
    assert json.loads(prepared.body)["model"] == model
    assert json.loads(prepared.headers["X-DashScope-DataInspection"]) == {"input": "disable", "output": "disable"}
    assert prepared.headers["X-DashScope-Async"] == "enable"


def test_generation_reports_permission_denial_without_resubmitting():
    denied = response({"code": "Forbidden", "message": "DataInspection permission denied"}, 403)
    with HappyWanClient(config.load_bailian_config(CFG)) as client, \
         mock.patch.object(client.session, "send", return_value=denied) as send:
        with pytest.raises(BailianError, match="HTTP 403.*DataInspection permission denied"):
            client.create_video(request())
    send.assert_called_once()


def test_text_payload_omits_wan3_only_fields():
    payload = build_payload(request(duration=45, ratio="21:9"))
    assert payload == {
        "model": "happywan",
        "input": {"prompt": "demo"},
        "parameters": {"reference_task_type": "auto", "resolution": "720P", "ratio": "21:9",
                       "duration": 45, "audio": True, "watermark": False},
    }
    assert build_payload(request(return_last_frame=True))["parameters"]["return_last_frame"] is True


def test_prime_payload_and_reject_unrelated_model():
    assert build_payload(request(model="happywan-prime"))["model"] == "happywan-prime"
    with pytest.raises(ValueError, match="model"):
        build_payload(request(model="wan3.0-video"))


@pytest.mark.parametrize("node", [happywan_nodes.HappyWanTextToVideo,
    happywan_nodes.HappyWanFrameToVideo, happywan_nodes.HappyWanReferenceToVideo])
def test_released_model_selector_preserves_existing_widgets(node):
    schema = node.INPUT_TYPES()
    assert list(schema["required"])[-1] == "return_last_frame"
    assert schema["optional"]["model"] == (["happywan", "happywan-prime"], {"default": "happywan"})
    assert node.CATEGORY == "HappyWan"


@pytest.mark.parametrize("model", ["happywan", "happywan-prime"])
@pytest.mark.parametrize("mode", ["text", "frame", "reference"])
def test_selected_model_reaches_async_hook(model, mode):
    result = VideoResult("https://h/v.mp4", "v", "t", "", "SUCCEEDED", {})
    hook = FakeHook(submit=result)
    image = np.zeros((1, 256, 256, 3), dtype=np.float32)
    with mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG), \
         mock.patch("wan3_api.nodes._workflow_hook", return_value=hook), \
         mock.patch.object(happywan_nodes, "load_oss_config", return_value=config.OssConfig(
             "host", "id", "secret", "bucket", "tmp", 86400, True)):
        if mode == "text":
            happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2, model=model)
        elif mode == "frame":
            happywan_nodes.HappyWanFrameToVideo().generate("demo", "480P", "16:9", 2, first_frame=image, model=model)
        else:
            happywan_nodes.HappyWanReferenceToVideo().generate("demo", "reference", "480P", "16:9", 2,
                                                            image_01=image, model=model)
    assert hook.submitted[0][0].model == model
    assert hook.submitted[0][2] == "happywan"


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
    result = video_result(detail, TaskSubmission("t", "r"))
    assert (result.video_url, result.last_frame_url, result.status) == ("https://h/v.mp4", "https://h/l.jpg", "SUCCEEDED")
    with pytest.raises(Exception, match="no video_url"):
        video_result({"output": {"task_status": "SUCCEEDED"}}, TaskSubmission("t", "r"))


def test_nodes_registered():
    names = set(wan3_api.NODE_CLASS_MAPPINGS)
    assert {"HappyWan Preview Text To Video", "HappyWan Preview Frame To Video",
            "HappyWan Preview Reference To Video", "HappyWan Preview Query Task",
            "Wan 3.0 API Reference To Video"} <= names


@pytest.mark.parametrize("model", ["happywan", "happywan-prime"])
def test_text_node_uses_selected_bailian_provider(model):
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4"}}),
        ]) as http,
    ):
        result = happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2, True, False, model=model)
    assert result == ("https://h/v.mp4", "t-1", "")
    first = http.call_args_list[0]
    assert first.args == ("POST", GEN)
    assert first.kwargs["json"]["model"] == model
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
    assert list(optional) == ["model"]  # the front end adds media sockets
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


class Blocker:
    pass


@pytest.mark.parametrize("provider", ["opc", "tencent", "vapeur", "kuaizi"])
@pytest.mark.parametrize("operation", ["generate", "query"])
def test_unsupported_provider_never_uploads_or_submits(provider, operation):
    hook = FakeHook()
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value={**CFG, "provider": provider}),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
        mock.patch.object(happywan_nodes, "OssClient") as oss,
        mock.patch("wan3_api.opc.requests.Session.request") as http,
    ):
        with pytest.raises(ValueError, match=f"provider={provider}"):
            if operation == "query":
                happywan_nodes.HappyWanQueryTask().query("task-1", False)
            else:
                happywan_nodes._generate(request(), [(MediaBlob(b"x", ".png", "image/png"), "Image", "Reference")])
    assert not hook.submitted
    oss.assert_not_called()
    http.assert_not_called()


class FakeHook:
    PROVIDERS = ("opc", "bailian", "happywan")

    def __init__(self, replay=None, submit=None):
        self.replay_result, self.submit_result, self.submitted = replay, submit, []

    def replay(self):
        return self.replay_result

    def submit(self, request, media=None, prompt_required=False, provider=None):
        self.submitted.append((request, list(media or []), provider))
        return self.submit_result


def test_hook_takes_text_call_and_holds_outputs():
    blocker = Blocker()
    hook = FakeHook(submit=VideoResult(blocker, blocker, blocker, "", "WAITING", {}))
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
        mock.patch("wan3_api.opc.requests.Session.request") as http,
    ):
        result = happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2, True, True)
    assert result == (blocker, blocker, blocker)
    request, media, provider = hook.submitted[0]
    assert provider == "happywan" and media == [] and request.return_last_frame is True
    http.assert_not_called()


def test_hook_replay_returns_ledger_result_with_last_frame():
    done = VideoResult("https://h/v.mp4", "t-9", "t-9", "", "SUCCEEDED", {"last_frame_url": "https://h/l.jpg"})
    hook = FakeHook(replay=done)
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value={"provider": "opc"}),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
    ):
        result = happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2, True, True)
    assert result == ("https://h/v.mp4", "t-9", "https://h/l.jpg")
    assert hook.submitted == []


def test_hook_receives_media_before_upload():
    image = np.zeros((1, 256, 256, 3), dtype=np.float32)
    hook = FakeHook(submit=VideoResult("https://h/v.mp4", "t", "t", "", "SUCCEEDED", {}))
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch.object(happywan_nodes, "load_oss_config",
                          return_value=config.OssConfig("host", "id", "secret", "bucket", "tmp", 86400, True)),
        mock.patch.object(happywan_nodes, "OssClient") as oss,
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
    ):
        result = happywan_nodes.HappyWanReferenceToVideo().generate(
            "图1", "reference", "480P", "adaptive", 2, image_01=image)
    assert result == ("https://h/v.mp4", "t", "")
    _, media, provider = hook.submitted[0]
    assert provider == "happywan" and [(c, u) for _, c, u in media] == [("Image", "Reference")]
    oss.assert_not_called()  # Account Manager uploads the media itself


def test_old_hook_without_happywan_keeps_sync_path():
    class OldHook(FakeHook):
        PROVIDERS = ("opc", "bailian", "kuaizi", "vapeur")
    hook = OldHook()
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4"}}),
        ]),
    ):
        assert happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2)[:2] == ("https://h/v.mp4", "t-1")
    assert hook.submitted == []


def test_hook_declined_falls_back_to_sync():
    hook = FakeHook(submit=None)
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=hook),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://h/v.mp4"}}),
        ]),
    ):
        assert happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2)[1] == "t-1"
    assert len(hook.submitted) == 1


def test_hook_error_is_not_retried_synchronously():
    class Failing(FakeHook):
        def submit(self, *args, **kwargs):
            raise RuntimeError("submission unknown")
    with (
        mock.patch.object(happywan_nodes, "load_json_config", return_value=CFG),
        mock.patch("wan3_api.nodes._workflow_hook", return_value=Failing()),
        mock.patch("wan3_api.opc.requests.Session.request") as http,
    ):
        with pytest.raises(RuntimeError, match="unknown"):
            happywan_nodes.HappyWanTextToVideo().generate("demo", "480P", "16:9", 2)
    http.assert_not_called()
