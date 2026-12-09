"""Unified Scene Graph schema — the contract shared by pipelines, viz, eval, SDK.

See OmniSG-Design.md §2. Grounding is attached per-node and is allowed to be
None (parse succeeded but grounding failed); consumers must render such nodes
in a degraded style instead of dropping them.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1"

Modality = Literal["text", "image", "video", "pointcloud", "rgbd"]


class TextSpan(BaseModel):
    start: int
    end: int  # exclusive, character offsets into the source text


class TextGrounding(BaseModel):
    type: Literal["text_span"] = "text_span"
    spans: list[TextSpan] = Field(default_factory=list)


class ImageGrounding(BaseModel):
    type: Literal["image_region"] = "image_region"
    bbox: Optional[list[float]] = None  # [x, y, w, h] in pixels
    mask_rle: Optional[str] = None  # COCO RLE


class VideoFrameRegion(BaseModel):
    frame: int
    time: Optional[float] = None  # seconds; lets viewers sync without knowing fps
    bbox: Optional[list[float]] = None
    mask_rle: Optional[str] = None


class VideoTrackGrounding(BaseModel):
    type: Literal["video_track"] = "video_track"
    time_range: Optional[list[float]] = None  # [t0, t1] seconds
    track: list[VideoFrameRegion] = Field(default_factory=list)


class Box3D(BaseModel):
    center: list[float]
    size: list[float]
    rotation: Optional[list[float]] = None  # [yaw]: upright (yaw-only) OBB, radians about the z axis


class PCSegmentGrounding(BaseModel):
    type: Literal["pc_segment"] = "pc_segment"
    bbox3d: Optional[Box3D] = None
    point_indices_uri: Optional[str] = None  # large arrays live outside the JSON


Grounding = Annotated[
    Union[TextGrounding, ImageGrounding, VideoTrackGrounding, PCSegmentGrounding],
    Field(discriminator="type"),
]


class Node(BaseModel):
    id: str
    track_id: Optional[str] = None  # video identity; distinct from per-frame image IDs
    label: str  # coarse-grained category (person, dog…), open vocabulary
    raw_label: Optional[str] = None  # fine-grained name (elderly lady, golden retriever…)
    attributes: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    grounding: Optional[Grounding] = None
    # Image node-first provenance. Optional defaults keep older graph JSON valid.
    referring_expression: Optional[str] = None
    discovery_confidence: Optional[float] = None
    discovery_source: Optional[Literal["primary", "supplemental"]] = None
    supplemental_round: Optional[int] = None
    grounding_confidence: Optional[float] = None
    grounding_status: Optional[Literal["grounded", "ambiguous", "ungrounded"]] = None
    grounding_failure_reason: Optional[str] = None
    initial_grounding_confidence: Optional[float] = None
    grounding_refinement_action: Optional[
        Literal["keep", "refine", "ambiguous", "not_found", "fallback_initial"]
    ] = None
    grounding_refinement_status: Optional[
        Literal["kept", "applied", "ambiguous", "not_found", "fallback_initial",
                "not_applicable", "missing"]
    ] = None
    grounding_refinement_confidence: Optional[float] = None
    grounding_refinement_issues: list[str] = Field(default_factory=list)


class Edge(BaseModel):
    id: str
    subject: str  # node id
    predicate: str  # canonical predicate (3D follows 3DSSG; other modalities use normalized predicates)
    raw_predicate: Optional[str] = None  # natural-language phrasing ("to the left of")
    object: str  # node id
    confidence: float = 1.0
    time_range: Optional[list[float]] = None  # video only
    evidence: Optional[dict] = None  # e.g. {"text_span": {"start": .., "end": ..}}


class Meta(BaseModel):
    schema_version: str = SCHEMA_VERSION
    modality: Modality
    source_file: Optional[str] = None
    pipeline: list[str] = Field(default_factory=list)
    model: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class SceneGraph(BaseModel):
    meta: Meta
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)

    def node(self, node_id: str) -> Optional[Node]:
        return next((n for n in self.nodes if n.id == node_id), None)

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        data = self.model_dump_json(indent=indent, exclude_none=True)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        return data

    @classmethod
    def from_json(cls, path: str) -> "SceneGraph":
        with open(path, encoding="utf-8") as f:
            return cls.model_validate_json(f.read())
