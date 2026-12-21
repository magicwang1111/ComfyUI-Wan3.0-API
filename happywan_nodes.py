"""ComfyUI nodes for Bailian HappyWan and HappyWan Prime.

These nodes respect the shared ``provider`` setting; currently only Bailian
is supported for HappyWan. When Account Manager's async Wan hook lists
the ``happywan`` provider, the paid call is handed to it and the worker is
released while Bailian renders; otherwise the node waits synchronously.
"""
from __future__ import annotations

import json
import re

from .config import load_bailian_config, load_json_config, load_oss_config, load_provider
from .happywan import (
    DURATIONS, MAX_MEDIA_SECONDS, MAX_REFERENCE_AUDIOS, MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEOS,
    MAX_VIDEO_BYTES, MODEL, MODELS, RATIOS, RESOLUTIONS, TASK_TYPES,
    HappyWanClient, HappyWanRequest, HappyWanResult, validate, video_result,
)
from .media import audio_to_blob, video_to_blob
from .image_files import required_image_inputs
from .models import MediaBlob, TaskSubmission
from . import nodes as wan_nodes
from .nodes import _cleanup, _file_info, _hook_call, _image_blobs, _object_key, _session_id
from .opc import OpcSubmissionUncertain, OpcTaskError
from .oss_client import OssClient
from .tencent_vod import sanitize_task

NODE_CATEGORY = "HappyWan"
NODE_PREFIX = "HappyWan Preview"
RETURN_TYPES = ("STRING", "STRING", "STRING")
RETURN_NAMES = ("video_url", "task_id", "last_frame_url")
HOOK_PROVIDER = "happywan"


def _async_hook():
    """Account Manager's hook, only when it knows how to run HappyWan calls.

    An older Account Manager lacks the provider; the node then keeps its
    synchronous path instead of handing it a request it cannot submit.
    """
    hook = wan_nodes._workflow_hook()
    if hook is None or HOOK_PROVIDER not in tuple(getattr(hook, "PROVIDERS", ()) or ()):
        return None
    return hook


def _api_config(data):
    provider = load_provider(data)
    if provider != "bailian":
        raise ValueError(f"HappyWan does not currently support provider={provider}. "
                         "Set provider=bailian; no request was submitted or routed to another provider.")
    return load_bailian_config(data)


def _generate(request: HappyWanRequest, media: list[tuple[MediaBlob, str, str]]) -> HappyWanResult:
    validate(request, [(item.get("Category"), item.get("Usage")) for item in request.file_infos]
             + [(category, usage) for _, category, usage in media])

    # Account Manager may own this call: answer before uploading anything so a
    # resumed prompt never re-uploads or resubmits.
    hook = _async_hook()
    if hook is not None:
        replayed = _hook_call(hook, "replay")
        if replayed is not None:
            return replayed

    data = load_json_config()
    api_config = _api_config(data)
    wan_nodes._archive_media(media)
    if not media:
        if hook is not None:
            handed = _hook_call(hook, "submit", request, [], prompt_required=False, provider=HOOK_PROVIDER)
            if handed is not None:
                return handed
        with HappyWanClient(api_config) as client:
            submission = client.create_video(request)
            return video_result(client.wait_for_task(submission.task_id), submission)

    oss_config = load_oss_config(data)
    if oss_config.signed_url_expires < api_config.max_wait_seconds + 600:
        raise ValueError("oss_signed_url_expires must be at least bailian_max_wait_seconds + 600 seconds.")
    if hook is not None:
        handed = _hook_call(hook, "submit", request, media, prompt_required=False, provider=HOOK_PROVIDER)
        if handed is not None:
            return handed
    object_keys: list[str] = []
    submission: TaskSubmission | None = None
    terminal = False
    submission_uncertain = False
    with OssClient(oss_config) as oss:
        try:
            for index, (blob, category, usage) in enumerate(media, start=1):
                object_key = _object_key(oss_config.prefix, request.session_id, blob.extension)
                try:
                    uploaded = oss.upload(object_key, blob, timeout=api_config.request_timeout)
                except Exception as exc:
                    raise RuntimeError(f"OSS {category} upload {index} failed: {exc}") from exc
                object_keys.append(uploaded.object_key)
                request.file_infos.append(_file_info(uploaded.url, category, usage))
            with HappyWanClient(api_config) as client:
                submission = client.create_video(request)
                try:
                    task = client.wait_for_task(submission.task_id)
                    terminal = True
                except OpcTaskError as exc:
                    terminal = exc.terminal
                    raise
                return video_result(task, submission)
        except OpcSubmissionUncertain:
            submission_uncertain = True
            raise
        finally:
            if oss_config.cleanup_after_task and not submission_uncertain and (submission is None or terminal):
                _cleanup(oss, object_keys)


def _required(*, ratio_default: str, task_type: bool = False) -> dict:
    required = {"prompt": ("STRING", {"multiline": True, "default": ""})}
    if task_type:
        required["reference_task_type"] = (TASK_TYPES, {
            "default": "reference",
            "tooltip": "reference: 参考生视频; edit: 编辑视频1 (ratio adaptive, duration -1); "
                       "extend: 延长视频1 (ratio adaptive); auto: 模型自动判断",
        })
    required.update({
        "resolution": (RESOLUTIONS, {"default": "720P"}),
        "ratio": (RATIOS, {"default": ratio_default}),
        "duration": (DURATIONS, {"default": 5, "tooltip": "-1 = smart duration; 2-45 seconds"}),
        "audio": ("BOOLEAN", {"default": True}),
        "return_last_frame": ("BOOLEAN", {"default": False}),
    })
    return required


def _request(prompt, resolution, ratio, duration, audio, return_last_frame, reference_task_type="auto", model=MODEL):
    return HappyWanRequest(
        prompt=str(prompt or ""), resolution=str(resolution), ratio=str(ratio), duration=int(duration),
        session_id=_session_id(), audio=bool(audio), reference_task_type=str(reference_task_type),
        return_last_frame=bool(return_last_frame), model=str(model),
    )


def _outputs(result):
    """Node outputs from a HappyWanResult or Account Manager's VideoResult.

    While Account Manager holds the prompt, every field is an ExecutionBlocker;
    reuse it for last_frame_url so nothing downstream runs on an empty value.
    """
    if getattr(result, "status", "") == "WAITING":
        return (result.video_url, result.task_id, result.video_url)
    last_frame_url = getattr(result, "last_frame_url", None)
    if last_frame_url is None:
        last_frame_url = (getattr(result, "raw", None) or {}).get("last_frame_url", "")
    return (result.video_url, result.task_id, str(last_frame_url or ""))


class HappyWanTextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _required(ratio_default="16:9"),
                "optional": {"model": (MODELS, {"default": MODEL})}}

    RETURN_TYPES = RETURN_TYPES
    RETURN_NAMES = RETURN_NAMES
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def generate(self, prompt, resolution, ratio, duration, audio=True, return_last_frame=False, model=MODEL):
        if not str(prompt or "").strip():
            raise ValueError("prompt is required for text-to-video.")
        request = _request(prompt, resolution, ratio, duration, audio, return_last_frame, model=model)
        return _outputs(_generate(request, []))


class HappyWanFrameToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _required(ratio_default="adaptive"),
                "optional": {"first_frame": ("IMAGE", {"lazy": True}), "last_frame": ("IMAGE", {"lazy": True}),
                             "model": (MODELS, {"default": MODEL})},
                "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = RETURN_TYPES
    RETURN_NAMES = RETURN_NAMES
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def check_lazy_status(self, dynprompt=None, unique_id=None, **kwargs):
        images = {name: kwargs[name] for name in ("first_frame", "last_frame") if name in kwargs}
        return required_image_inputs(dynprompt, unique_id, images)

    def generate(self, prompt, resolution, ratio, duration, audio=True, return_last_frame=False,
                 first_frame=None, last_frame=None, dynprompt=None, unique_id=None, model=MODEL):
        first = _image_blobs(first_frame, dynprompt, unique_id, "first_frame", 1)
        last = _image_blobs(last_frame, dynprompt, unique_id, "last_frame", 1)
        if not first and not last:
            raise ValueError("Connect first_frame, last_frame, or both.")
        media = [(blob, "Image", "FirstFrame") for blob in first] + [(blob, "Image", "LastFrame") for blob in last]
        request = _request(prompt, resolution, ratio, duration, audio, return_last_frame, model=model)
        return _outputs(_generate(request, media))


DYNAMIC_INPUT_PATTERN = re.compile(r"^(image|video|audio)_(\d{2})$")
DYNAMIC_INPUT_LIMITS = {"image": MAX_REFERENCE_IMAGES, "video": MAX_REFERENCE_VIDEOS, "audio": MAX_REFERENCE_AUDIOS}
DYNAMIC_INPUT_TYPES = {"image": "IMAGE", "video": "VIDEO", "audio": "AUDIO"}


class DynamicMediaInputs(dict):
    """Accepts image_01..image_50, video_01..video_10 and audio_01..audio_10.

    The front end (web/js/happywanDynamicInputs.js) adds one empty socket per
    media type as the previous one is connected, so the node starts small.
    """

    def __contains__(self, key):
        return super().__contains__(key) or self._input_type(key) is not None

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        input_type = self._input_type(key)
        if input_type is None:
            raise KeyError(key)
        return (input_type, {"lazy": True}) if input_type == "IMAGE" else (input_type,)

    def get(self, key, default=None):
        return self[key] if key in self else default

    @staticmethod
    def _input_type(key):
        match = DYNAMIC_INPUT_PATTERN.fullmatch(str(key))
        if not match or not 1 <= int(match.group(2)) <= DYNAMIC_INPUT_LIMITS[match.group(1)]:
            return None
        return DYNAMIC_INPUT_TYPES[match.group(1)]


def _dynamic_inputs(kwargs, media_type):
    """Connected inputs of one media type, in socket order (图1 = image_01)."""
    found = []
    for name, value in kwargs.items():
        match = DYNAMIC_INPUT_PATTERN.fullmatch(str(name))
        if match and match.group(1) == media_type:
            found.append((int(match.group(2)), name, value))
    return sorted(found)


class HappyWanReferenceToVideo:
    """全能参考: images, videos and audios in any combination; also edit/extend."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _required(ratio_default="adaptive", task_type=True),
                "optional": DynamicMediaInputs(model=(MODELS, {"default": MODEL})),
                "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = RETURN_TYPES
    RETURN_NAMES = RETURN_NAMES
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def check_lazy_status(self, dynprompt=None, unique_id=None, **kwargs):
        images = {name: value for _, name, value in _dynamic_inputs(kwargs, "image")}
        return required_image_inputs(dynprompt, unique_id, images)

    def generate(self, prompt, reference_task_type, resolution, ratio, duration, audio=True,
                 return_last_frame=False, dynprompt=None, unique_id=None, model=MODEL, **kwargs):
        images = []
        for _, name, value in _dynamic_inputs(kwargs, "image"):
            # One image per socket keeps 图N equal to image_NN.
            images.extend(_image_blobs(value, dynprompt, unique_id, name, 1))
        videos = [video_to_blob(value, MAX_MEDIA_SECONDS, MAX_VIDEO_BYTES)
                  for _, _, value in _dynamic_inputs(kwargs, "video") if value is not None]
        audios = [audio_to_blob(value, MAX_MEDIA_SECONDS)
                  for _, _, value in _dynamic_inputs(kwargs, "audio") if value is not None]
        if len(images) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"At most {MAX_REFERENCE_IMAGES} reference images are supported.")
        if not images and not videos and not audios:
            raise ValueError("Reference mode requires at least one image, video, or audio.")
        if sum(blob.duration or 0 for blob in videos) > MAX_MEDIA_SECONDS:
            raise ValueError(f"Reference video total duration must not exceed {MAX_MEDIA_SECONDS} seconds.")
        if sum(blob.duration or 0 for blob in audios) > MAX_MEDIA_SECONDS:
            raise ValueError(f"Reference audio total duration must not exceed {MAX_MEDIA_SECONDS} seconds.")
        media = ([(blob, "Image", "Reference") for blob in images]
                 + [(blob, "Video", "Reference") for blob in videos]
                 + [(blob, "Audio", "Reference") for blob in audios])
        request = _request(prompt, resolution, ratio, duration, audio, return_last_frame, reference_task_type, model)
        return _outputs(_generate(request, media))


class HappyWanQueryTask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"task_id": ("STRING", {"default": ""}),
                             "wait_for_completion": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("status", "video_url", "last_frame_url", "task_id", "result_json")
    FUNCTION = "query"
    CATEGORY = NODE_CATEGORY

    def query(self, task_id, wait_for_completion=True):
        task_id = str(task_id or "").strip()
        if not task_id:
            raise ValueError("task_id is required.")
        with HappyWanClient(_api_config(load_json_config())) as client:
            detail = client.wait_for_task(task_id) if wait_for_completion else client.describe_task(task_id)
            status = client.check_task(detail, task_id)
        video_url = last_frame_url = ""
        if status == "SUCCEEDED":
            result = video_result(detail, TaskSubmission(task_id, str(detail.get("request_id") or "")))
            video_url, last_frame_url = result.video_url, result.last_frame_url
        result_json = json.dumps(sanitize_task(detail), ensure_ascii=False, separators=(",", ":"))
        return (status, video_url, last_frame_url, task_id, result_json)


NODE_CLASS_MAPPINGS = {
    f"{NODE_PREFIX} Text To Video": HappyWanTextToVideo,
    f"{NODE_PREFIX} Frame To Video": HappyWanFrameToVideo,
    f"{NODE_PREFIX} Reference To Video": HappyWanReferenceToVideo,
    f"{NODE_PREFIX} Query Task": HappyWanQueryTask,
}

NODE_DISPLAY_NAME_MAPPINGS = {key: key.replace(NODE_PREFIX, "HappyWan", 1) for key in NODE_CLASS_MAPPINGS}
