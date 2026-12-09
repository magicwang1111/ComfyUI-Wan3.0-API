"""Bailian HappyWan and HappyWan Prime video generation.

Same DashScope async protocol as Wan 3.0 on Bailian, but different parameters:
no ``prompt_extend`` / ``seed``, a ``reference_task_type`` switch, durations up
to 45 s, larger media limits, and an optional last-frame image in the result.
Only Bailian serves this model, so it always uses the Bailian configuration.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .bailian import BailianClient, BailianError, BailianSubmissionUncertain, BailianTaskError
from .models import TaskSubmission

MODEL = "happywan"
MODELS = [MODEL, "happywan-prime"]
LABEL = "HappyWan"
RESOLUTIONS = ["480P", "720P", "1080P"]
RATIOS = ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
TASK_TYPES = ["auto", "reference", "edit", "extend"]
DURATIONS = [-1, *range(2, 46)]
PROMPT_MAX_CHARS = 20000
MAX_REFERENCE_IMAGES = 50
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIOS = 10
MAX_MEDIA_SECONDS = 45
MAX_VIDEO_BYTES = 200 * 1024 * 1024
FRAME_TYPES = {"first_frame", "last_frame"}
REFERENCE_TYPES = {"reference_image", "reference_video", "reference_audio"}
MEDIA_TYPES = {
    ("Image", "FirstFrame"): "first_frame",
    ("Image", "LastFrame"): "last_frame",
    ("Image", "Reference"): "reference_image",
    ("Video", "Reference"): "reference_video",
    ("Audio", "Reference"): "reference_audio",
}


@dataclass
class HappyWanRequest:
    prompt: str
    resolution: str
    ratio: str
    duration: int
    session_id: str
    audio: bool = True
    reference_task_type: str = "auto"
    return_last_frame: bool = False
    file_infos: list[dict[str, Any]] = field(default_factory=list)
    model: str = MODEL


@dataclass(frozen=True)
class HappyWanResult:
    video_url: str
    last_frame_url: str
    task_id: str
    status: str
    raw: dict[str, Any]
    request_id: str = ""

    @property
    def video_id(self) -> str:
        # Bailian has no separate video id; Account Manager records one anyway.
        return self.task_id


def validate(request: HappyWanRequest, categories: list[tuple[str, str]]) -> None:
    """Check the request plus every media item (uploaded or still local)."""
    if request.model not in MODELS:
        raise ValueError(f"model must be one of: {', '.join(MODELS)}")
    if request.resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of: {', '.join(RESOLUTIONS)}")
    if request.ratio not in RATIOS:
        raise ValueError(f"ratio must be one of: {', '.join(RATIOS)}")
    if request.reference_task_type not in TASK_TYPES:
        raise ValueError(f"reference_task_type must be one of: {', '.join(TASK_TYPES)}")
    if request.duration != -1 and not 2 <= request.duration <= 45:
        raise ValueError("duration must be -1 (smart duration) or between 2 and 45 seconds.")
    if len(request.prompt) > PROMPT_MAX_CHARS:
        raise ValueError(f"prompt must be {PROMPT_MAX_CHARS} characters or fewer.")
    if any(item not in MEDIA_TYPES for item in categories):
        raise ValueError(f"Unsupported {LABEL} media category/usage.")
    counts = Counter(MEDIA_TYPES[item] for item in categories)
    if not categories and not request.prompt.strip():
        raise ValueError(f"{LABEL} requires a prompt or media.")
    for kind, maximum in {"first_frame": 1, "last_frame": 1, "reference_image": MAX_REFERENCE_IMAGES,
                          "reference_video": MAX_REFERENCE_VIDEOS,
                          "reference_audio": MAX_REFERENCE_AUDIOS}.items():
        if counts[kind] > maximum:
            raise ValueError(f"{LABEL} supports at most {maximum} {kind} inputs.")
    frames = sum(counts[kind] for kind in FRAME_TYPES)
    if frames and frames != len(categories):
        raise ValueError(f"{LABEL} first/last frames cannot be mixed with reference media.")
    task_type = request.reference_task_type
    if not counts.keys() & REFERENCE_TYPES and task_type != "auto":
        raise ValueError(f"{LABEL} text-to-video and frame-to-video require reference_task_type auto.")
    if task_type in {"edit", "extend"}:
        if not counts["reference_video"]:
            raise ValueError(f"{LABEL} {task_type} requires at least one reference video.")
        if request.ratio != "adaptive":
            raise ValueError(f"{LABEL} {task_type} requires ratio adaptive.")
    if task_type == "edit" and request.duration != -1:
        raise ValueError(f"{LABEL} edit requires duration -1 (output follows the input video).")


def build_payload(request: HappyWanRequest) -> dict:
    validate(request, [(item.get("Category"), item.get("Usage")) for item in request.file_infos])
    input_data: dict[str, Any] = {}
    if request.prompt.strip():
        input_data["prompt"] = request.prompt
    media = []
    for item in request.file_infos:
        url = str(item.get("Url") or "").strip()
        parsed = urlsplit(url)
        if not (parsed.scheme in {"http", "https"} and parsed.netloc):
            raise ValueError(f"{LABEL} media must use a public HTTP(S) URL.")
        media.append({"type": MEDIA_TYPES[(item["Category"], item["Usage"])], "url": url})
    if media:
        input_data["media"] = media
    # prompt_extend and seed are not accepted by this model; never send them.
    parameters = {
        "reference_task_type": request.reference_task_type,
        "resolution": request.resolution,
        "ratio": request.ratio,
        "duration": request.duration,
        "audio": request.audio,
        "watermark": False,
    }
    if request.return_last_frame:
        parameters["return_last_frame"] = True
    return {"model": request.model, "input": input_data, "parameters": parameters}


class HappyWanClient(BailianClient):
    """Bailian client for HappyWan and HappyWan Prime.

    ``create_video`` / ``describe_task`` / ``check_task`` and ``video_result``
    below are the interface Account Manager's async Wan adapter drives.
    """

    LABEL = LABEL

    def create_video(self, request: HappyWanRequest, *, prompt_required: bool = False) -> TaskSubmission:
        return self.submit_payload(build_payload(request))


def video_result(detail: dict, submission: TaskSubmission) -> HappyWanResult:
    task_id = submission.task_id
    output = detail.get("output") if isinstance(detail.get("output"), dict) else {}
    url = str(output.get("video_url") or "")
    if not url:
        raise BailianTaskError(f"{LABEL} task {task_id} completed but returned no video_url.", task_id, True)
    return HappyWanResult(url, str(output.get("last_frame_url") or ""), task_id,
                          HappyWanClient.status(detail), detail, submission.request_id)
