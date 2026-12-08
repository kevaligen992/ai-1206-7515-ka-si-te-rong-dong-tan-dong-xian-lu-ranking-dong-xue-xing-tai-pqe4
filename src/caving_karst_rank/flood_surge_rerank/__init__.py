"""Underground river flash-flood half-open window exclusion and time-sensitive reranking."""

from .contracts import (
    FloodExcludedCave,
    FloodHazardWindow,
    FloodOverlapConflict,
    FloodRerankCandidate,
    FloodRerankResult,
    FloodWindowError,
    SegmentAdjudication,
    SegmentFloodWarning,
)
from .service import (
    FloodSurgeRerankService,
    build_segment_warning,
    parse_utc_epoch,
    rerank_for_flood_windows,
    resolve_effective_warnings,
)

__all__ = [
    "FloodExcludedCave",
    "FloodHazardWindow",
    "FloodOverlapConflict",
    "FloodRerankCandidate",
    "FloodRerankResult",
    "FloodSurgeRerankService",
    "FloodWindowError",
    "SegmentAdjudication",
    "SegmentFloodWarning",
    "build_segment_warning",
    "parse_utc_epoch",
    "rerank_for_flood_windows",
    "resolve_effective_warnings",
]
