"""Half-open UTC flood hazard filtering, water-connectivity adjudication, and reranking.

The service blends two warning planes:

1. Legacy per-cave ``flood_windows`` / ``global_blackouts`` kept for backward
   compatibility.
2. Versioned, segment-bound ``flood_warnings`` carried by the active policy
   payload. Warnings belong to shared water segments; every route that
   traverses an adjudicated segment is ruled no-entry, including upstream dry
   galleries with no warning of their own.

Warning lifecycle safety:

* Each ``warning_id`` may appear in multiple revisions; only the highest
  ``revision`` record is authoritative, so late-arriving stale records can
  never re-ban a passage.
* A highest-revision record with ``status == "withdrawn"`` drops the warning
  entirely; withdrawal therefore reopens the passage.
* When two *effective* warnings from different source caves overlap on the
  same segment and the entry instant falls inside the overlap, the no-entry
  evidence carries both warning IDs so the ban can be traced to two alerts.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Sequence

from .contracts import (
    FloodExcludedCave,
    FloodHazardWindow,
    FloodOverlapConflict,
    FloodRerankCandidate,
    FloodRerankedEntry,
    FloodRerankResult,
    FloodWindowError,
    SegmentAdjudication,
    SegmentFloodWarning,
)


def parse_utc_epoch(timestamp_str: str) -> tuple[str, int]:
    """Parse ISO-8601 string with Z or offset into canonical UTC ISO string and integer epoch."""
    raw = str(timestamp_str).strip()
    if not raw:
        raise FloodWindowError("EMPTY_TIMESTAMP", "Timestamp cannot be empty")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if " " in raw and "T" not in raw:
        raw = raw.replace(" ", "T", 1)
    if re.search(r"[+-]\d{4}$", raw):
        raw = raw[:-2] + ":" + raw[-2:]
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise FloodWindowError("MALFORMED_TIMESTAMP", f"Invalid ISO timestamp: {timestamp_str}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), int(dt_utc.timestamp())


def build_hazard_window(cave_id: str, raw_window: dict[str, Any]) -> FloodHazardWindow:
    """Validate and normalize one flood hazard window into UTC half-open [start, end)."""
    win_id = str(raw_window.get("window_id", "FW-UNKNOWN")).strip()
    start_str = str(raw_window.get("start_utc", "")).strip()
    end_str = str(raw_window.get("end_utc", "")).strip()
    start_iso, start_epoch = parse_utc_epoch(start_str)
    end_iso, end_epoch = parse_utc_epoch(end_str)
    if end_epoch <= start_epoch:
        raise FloodWindowError(
            "INVALID_HALF_OPEN_RANGE",
            f"Flood window {win_id} must satisfy start < end, got [{start_iso}, {end_iso})",
        )
    return FloodHazardWindow(
        window_id=win_id,
        cave_id=str(raw_window.get("cave_id", cave_id)),
        start_utc=start_iso,
        end_utc=end_iso,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        severity=str(raw_window.get("severity", "moderate")).lower(),
        reason=str(raw_window.get("reason", "")),
    )


def build_segment_warning(raw_warning: dict[str, Any]) -> SegmentFloodWarning:
    """Validate one raw segment flood-warning revision into a normalized record."""
    warning_id = str(raw_warning.get("warning_id", "")).strip()
    if not warning_id:
        raise FloodWindowError("MISSING_WARNING_ID", "Each flood warning requires a non-empty warning_id")
    segment_id = str(raw_warning.get("segment_id", "")).strip()
    if not segment_id:
        raise FloodWindowError(
            "MISSING_SEGMENT_ID",
            f"Flood warning {warning_id} requires a non-empty segment_id",
        )
    try:
        revision = int(raw_warning.get("revision", 1))
    except (TypeError, ValueError) as exc:
        raise FloodWindowError(
            "INVALID_WARNING_REVISION",
            f"Flood warning {warning_id} revision must be an integer",
        ) from exc
    if revision < 1:
        raise FloodWindowError(
            "INVALID_WARNING_REVISION",
            f"Flood warning {warning_id} revision must be >= 1, got {revision}",
        )
    status = str(raw_warning.get("status", "active")).strip().lower()
    if status not in ("active", "withdrawn"):
        raise FloodWindowError(
            "INVALID_WARNING_STATUS",
            f"Flood warning {warning_id} status must be active or withdrawn, got {status}",
        )
    start_iso, start_epoch = parse_utc_epoch(str(raw_warning.get("start_utc", "")))
    end_iso, end_epoch = parse_utc_epoch(str(raw_warning.get("end_utc", "")))
    if end_epoch <= start_epoch:
        raise FloodWindowError(
            "INVALID_HALF_OPEN_RANGE",
            f"Flood warning {warning_id} must satisfy start < end, got [{start_iso}, {end_iso})",
        )
    return SegmentFloodWarning(
        warning_id=warning_id,
        segment_id=segment_id,
        source_cave_id=str(raw_warning.get("source_cave_id", "")).strip(),
        revision=revision,
        status=status,
        start_utc=start_iso,
        end_utc=end_iso,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        severity=str(raw_warning.get("severity", "moderate")).lower(),
        reason=str(raw_warning.get("reason", "")),
    )


def resolve_effective_warnings(
    raw_warnings: Sequence[dict[str, Any]],
) -> tuple[tuple[SegmentFloodWarning, ...], tuple[str, ...]]:
    """Collapse warning revisions to the authoritative record per warning_id.

    Returns the effective (highest-revision, non-withdrawn) warnings plus the
    warning_ids that were skipped because they were withdrawn or superseded by
    a later revision. Stale late-arriving records never survive this step.
    """
    latest_by_id: dict[str, SegmentFloodWarning] = {}
    raw_records: list[SegmentFloodWarning] = [build_segment_warning(item) for item in raw_warnings]
    for record in raw_records:
        incumbent = latest_by_id.get(record.warning_id)
        if incumbent is None or record.revision > incumbent.revision:
            latest_by_id[record.warning_id] = record

    effective: list[SegmentFloodWarning] = []
    skipped: list[str] = []
    for record in raw_records:
        winner = latest_by_id[record.warning_id]
        if record.revision < winner.revision or winner.is_withdrawn:
            skipped.append(record.warning_id)
    for winner in latest_by_id.values():
        if not winner.is_withdrawn:
            effective.append(winner)

    effective.sort(key=lambda w: (w.segment_id, w.start_epoch, w.warning_id))
    # Preserve deterministic skip reporting while removing duplicates.
    seen: set[str] = set()
    skipped_unique: list[str] = []
    for warning_id in skipped:
        if warning_id not in seen:
            seen.add(warning_id)
            skipped_unique.append(warning_id)
    return tuple(effective), tuple(skipped_unique)


class FloodSurgeRerankService:
    """Filters half-open [start, end) surge windows and reranks routes by surge proximity."""

    MORPHOLOGY_RISK_FACTOR: dict[str, float] = {
        "stream": 1.0,
        "shaft": 0.6,
        "dry_gallery": 0.15,
    }

    def __init__(self) -> None:
        self._cache: dict[tuple[Any, ...], FloodRerankResult] = {}
        self._invalidation_count = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str = "") -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._invalidation_count += 1
        return cleared

    def rerank(
        self,
        candidates: Sequence[FloodRerankCandidate],
        target_entry_time: str,
        global_blackouts: Sequence[dict[str, Any]] = (),
        pre_surge_buffer_minutes: int = 45,
        config_hash: str = "default-flood-v1",
        flood_warnings: Sequence[dict[str, Any]] = (),
    ) -> FloodRerankResult:
        if pre_surge_buffer_minutes < 0:
            raise FloodWindowError("INVALID_BUFFER_MINUTES", "pre_surge_buffer_minutes must be >= 0")

        target_utc, target_epoch = parse_utc_epoch(target_entry_time)
        effective_warnings, skipped_warning_ids = resolve_effective_warnings(flood_warnings)
        cache_key = (
            config_hash,
            target_utc,
            pre_surge_buffer_minutes,
            tuple(c.cave_id for c in candidates),
            tuple(w.warning_id for w in effective_warnings),
            tuple(skipped_warning_ids),
        )
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return FloodRerankResult(
                config_hash=cached.config_hash,
                target_entry_utc=cached.target_entry_utc,
                cache_hit=True,
                surviving=cached.surviving,
                excluded=cached.excluded,
                overlap_conflicts=cached.overlap_conflicts,
                segment_adjudications=cached.segment_adjudications,
                effective_warnings=cached.effective_warnings,
                skipped_warning_ids=cached.skipped_warning_ids,
            )

        global_by_cave: dict[str, list[FloodHazardWindow]] = {}
        for raw_g in global_blackouts:
            cid = str(raw_g.get("cave_id", "")).strip()
            if cid:
                win = build_hazard_window(cid, raw_g)
                global_by_cave.setdefault(cid, []).append(win)

        # Index effective segment warnings and detect cross-cave overlap conflicts.
        warnings_by_segment: dict[str, list[SegmentFloodWarning]] = {}
        for warning in effective_warnings:
            warnings_by_segment.setdefault(warning.segment_id, []).append(warning)
        for segment_warnings in warnings_by_segment.values():
            segment_warnings.sort(key=lambda w: (w.start_epoch, w.end_epoch, w.warning_id))

        conflicts: list[FloodOverlapConflict] = []
        segment_conflicts: dict[str, list[FloodOverlapConflict]] = {}
        for segment_id, segment_warnings in warnings_by_segment.items():
            for i in range(len(segment_warnings)):
                for j in range(i + 1, len(segment_warnings)):
                    left, right = segment_warnings[i], segment_warnings[j]
                    if left.overlaps(right):
                        conflict = FloodOverlapConflict(
                            cave_id=left.source_cave_id or segment_id,
                            first_window_id=left.warning_id,
                            second_window_id=right.warning_id,
                            scope="segment",
                            segment_id=segment_id,
                        )
                        conflicts.append(conflict)
                        segment_conflicts.setdefault(segment_id, []).append(conflict)

        # System adjudication: for each traversed segment decide the active ban
        # at target_entry_time. Overlap of two distinct source caves at that
        # instant upgrades the ruling to dual-warning corroboration.
        adjudications = self._adjudicate_segments(
            warnings_by_segment=warnings_by_segment,
            segment_conflicts=segment_conflicts,
            target_epoch=target_epoch,
            candidates=candidates,
        )
        ban_by_segment: dict[str, SegmentAdjudication] = {a.segment_id: a for a in adjudications}

        surviving: list[FloodRerankedEntry] = []
        excluded: list[FloodExcludedCave] = []

        for cand in candidates:
            windows = [build_hazard_window(cand.cave_id, w) for w in cand.flood_windows]
            windows.extend(global_by_cave.get(cand.cave_id, []))
            windows.sort(key=lambda w: (w.start_epoch, w.end_epoch, w.window_id))

            # Pairwise overlap detection on legacy [start, end) intervals.
            for i in range(len(windows)):
                for j in range(i + 1, len(windows)):
                    if windows[i].overlaps(windows[j]):
                        conflicts.append(
                            FloodOverlapConflict(
                                cave_id=cand.cave_id,
                                first_window_id=windows[i].window_id,
                                second_window_id=windows[j].window_id,
                            )
                        )

            # 1) Connectivity ruling first: any traversed segment adjudicated
            #    as no-entry bans the whole route (upstream gallery included).
            hit_segment = next(
                (ban_by_segment[sid] for sid in cand.traversed_segments if sid in ban_by_segment),
                None,
            )
            if hit_segment is not None:
                dual = hit_segment.code == "OVERLAP_FLOOD_WINDOW"
                excluded.append(
                    FloodExcludedCave(
                        cave_id=cand.cave_id,
                        name=cand.name,
                        morphology=cand.morphology,
                        window_id=hit_segment.warning_ids[0],
                        start_utc=hit_segment.start_utc,
                        end_utc=hit_segment.end_utc,
                        code=hit_segment.code,
                        scope="segment",
                        segment_id=hit_segment.segment_id,
                        evidence_warning_ids=hit_segment.warning_ids if dual else hit_segment.warning_ids[:1],
                    )
                )
                continue

            # 2) Legacy per-cave / global half-open window hit.
            hit_window = next((w for w in windows if w.contains_epoch(target_epoch)), None)
            if hit_window is not None:
                excluded.append(
                    FloodExcludedCave(
                        cave_id=cand.cave_id,
                        name=cand.name,
                        morphology=cand.morphology,
                        window_id=hit_window.window_id,
                        start_utc=hit_window.start_utc,
                        end_utc=hit_window.end_utc,
                    )
                )
                continue

            # Pre-surge proximity: consider both own windows and connected
            # segment warnings, so an upstream gallery still feels the surge.
            future_minutes = [
                (w.start_epoch - target_epoch) / 60.0
                for w in windows
                if w.start_epoch > target_epoch
            ]
            for sid in cand.traversed_segments:
                for warning in warnings_by_segment.get(sid, ()):
                    if warning.start_epoch > target_epoch:
                        future_minutes.append((warning.start_epoch - target_epoch) / 60.0)
            nearest_min = min(future_minutes) if future_minutes else None
            penalty = 0.0
            if nearest_min is not None and pre_surge_buffer_minutes > 0 and nearest_min < pre_surge_buffer_minutes:
                proximity = 1.0 - (nearest_min / float(pre_surge_buffer_minutes))
                morph_factor = self.MORPHOLOGY_RISK_FACTOR.get(cand.morphology, 0.5)
                penalty = round(1.5 * proximity * morph_factor, 8)

            surviving.append(
                FloodRerankedEntry(
                    cave_id=cand.cave_id,
                    name=cand.name,
                    morphology=cand.morphology,
                    base_score=cand.base_score,
                    time_adjusted_score=cand.base_score - penalty,
                    pre_surge_penalty=penalty,
                    minutes_to_next_surge=nearest_min,
                    traversed_segments=tuple(cand.traversed_segments),
                )
            )

        surviving.sort(key=lambda item: (-item.time_adjusted_score, item.cave_id))
        conflicts.sort(key=lambda c: (c.scope, c.segment_id, c.cave_id, c.first_window_id, c.second_window_id))
        result = FloodRerankResult(
            config_hash=config_hash,
            target_entry_utc=target_utc,
            cache_hit=False,
            surviving=tuple(surviving),
            excluded=tuple(excluded),
            overlap_conflicts=tuple(conflicts),
            segment_adjudications=tuple(adjudications),
            effective_warnings=effective_warnings,
            skipped_warning_ids=skipped_warning_ids,
        )
        self._cache[cache_key] = result
        return result

    @staticmethod
    def _adjudicate_segments(
        warnings_by_segment: dict[str, list[SegmentFloodWarning]],
        segment_conflicts: dict[str, list[FloodOverlapConflict]],
        target_epoch: int,
        candidates: Sequence[FloodRerankCandidate],
    ) -> list[SegmentAdjudication]:
        """Build the system no-entry ruling per segment at target_epoch."""
        touched_segments: set[str] = set()
        for cand in candidates:
            touched_segments.update(cand.traversed_segments)

        adjudications: list[SegmentAdjudication] = []
        for segment_id in sorted(touched_segments):
            active = [w for w in warnings_by_segment.get(segment_id, ()) if w.contains_epoch(target_epoch)]
            if not active:
                continue
            distinct_sources = {w.source_cave_id for w in active if w.source_cave_id}
            # Dual-warning corroboration requires two alerts from different
            # passages overlapping at the entry instant on the same segment.
            conflict_pairs = segment_conflicts.get(segment_id, [])
            dual_pair: FloodOverlapConflict | None = None
            for conflict in conflict_pairs:
                left = next((w for w in active if w.warning_id == conflict.first_window_id), None)
                right = next((w for w in active if w.warning_id == conflict.second_window_id), None)
                if left is not None and right is not None and left.source_cave_id != right.source_cave_id:
                    dual_pair = conflict
                    break
            if dual_pair is not None:
                left = next(w for w in active if w.warning_id == dual_pair.first_window_id)
                right = next(w for w in active if w.warning_id == dual_pair.second_window_id)
                overlap_start = max(left.start_epoch, right.start_epoch)
                overlap_end = min(left.end_epoch, right.end_epoch)
                adjudications.append(
                    SegmentAdjudication(
                        segment_id=segment_id,
                        code="OVERLAP_FLOOD_WINDOW",
                        warning_ids=(left.warning_id, right.warning_id),
                        source_cave_ids=tuple(sorted(distinct_sources)),
                        start_utc=_epoch_to_utc(overlap_start),
                        end_utc=_epoch_to_utc(overlap_end),
                    )
                )
                continue
            anchor = sorted(active, key=lambda w: (w.start_epoch, w.warning_id))[0]
            adjudications.append(
                SegmentAdjudication(
                    segment_id=segment_id,
                    code="SEGMENT_FLOOD_BANNED",
                    warning_ids=(anchor.warning_id,),
                    source_cave_ids=(anchor.source_cave_id,) if anchor.source_cave_id else (),
                    start_utc=anchor.start_utc,
                    end_utc=anchor.end_utc,
                )
            )
        return adjudications


def _epoch_to_utc(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rerank_for_flood_windows(
    candidates: Sequence[FloodRerankCandidate],
    target_entry_time: str,
    global_blackouts: Sequence[dict[str, Any]] = (),
    pre_surge_buffer_minutes: int = 45,
    config_hash: str = "default-flood-v1",
    flood_warnings: Sequence[dict[str, Any]] = (),
) -> FloodRerankResult:
    """Convenience entry point for UTC half-open flood hazard reranking."""
    return FloodSurgeRerankService().rerank(
        candidates=candidates,
        target_entry_time=target_entry_time,
        global_blackouts=global_blackouts,
        pre_surge_buffer_minutes=pre_surge_buffer_minutes,
        config_hash=config_hash,
        flood_warnings=flood_warnings,
    )
