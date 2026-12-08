"""Unit tests for water-connectivity flood adjudication, dual-warning overlap,
warning withdrawal/revision lifecycle, and version-pinned reranking."""

from __future__ import annotations

import unittest

from caving_karst_rank.flood_surge_rerank import (
    FloodRerankCandidate,
    FloodSurgeRerankService,
    FloodWindowError,
    resolve_effective_warnings,
)


def _warning(
    warning_id: str,
    segment_id: str,
    source_cave_id: str,
    start: str,
    end: str,
    revision: int = 1,
    status: str = "active",
) -> dict:
    return {
        "warning_id": warning_id,
        "segment_id": segment_id,
        "source_cave_id": source_cave_id,
        "revision": revision,
        "status": status,
        "start_utc": start,
        "end_utc": end,
        "severity": "high",
        "reason": "支洞涨水",
    }


class TestWaterConnectivityAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FloodSurgeRerankService()

    def test_upstream_dry_gallery_banned_via_connected_segment_without_own_window(self) -> None:
        # Branch stream cave raises on WS-YANZIGOU-TRIB; the upstream main dry
        # gallery has NO flood window of its own but traverses the same segment.
        branch = FloodRerankCandidate(
            cave_id="CAVE-BRANCH",
            name="燕子沟支洞",
            morphology="stream",
            base_score=3.0,
            traversed_segments=("WS-YANZIGOU-TRIB",),
        )
        upstream_gallery = FloodRerankCandidate(
            cave_id="CAVE-UP-DRY",
            name="上游干廊（无自身预警）",
            morphology="dry_gallery",
            base_score=2.6,
            traversed_segments=("WS-YANZIGOU-TRIB",),
        )
        unrelated = FloodRerankCandidate(
            cave_id="CAVE-SAFE",
            name="九重天旱段",
            morphology="dry_gallery",
            base_score=1.5,
            traversed_segments=("WS-ISOLATED",),
        )
        warnings = [
            _warning(
                "WA-01",
                "WS-YANZIGOU-TRIB",
                "CAVE-BRANCH",
                "2026-06-15T03:00:00Z",
                "2026-06-15T06:00:00Z",
            )
        ]

        res = self.service.rerank(
            [branch, upstream_gallery, unrelated],
            target_entry_time="2026-06-15T04:00:00Z",
            flood_warnings=warnings,
        )

        excluded = {ex.cave_id: ex for ex in res.excluded}
        self.assertEqual(set(excluded), {"CAVE-BRANCH", "CAVE-UP-DRY"})
        ruling = excluded["CAVE-UP-DRY"]
        self.assertEqual(ruling.scope, "segment")
        self.assertEqual(ruling.segment_id, "WS-YANZIGOU-TRIB")
        self.assertEqual(ruling.code, "SEGMENT_FLOOD_BANNED")
        # The ban remains traceable to the single branch warning.
        self.assertEqual(ruling.evidence_warning_ids, ("WA-01",))
        self.assertEqual(ruling.window_id, "WA-01")
        self.assertEqual([s.cave_id for s in res.surviving], ["CAVE-SAFE"])

        adj = {a.segment_id: a for a in res.segment_adjudications}
        self.assertIn("WS-YANZIGOU-TRIB", adj)
        self.assertEqual(adj["WS-YANZIGOU-TRIB"].source_cave_ids, ("CAVE-BRANCH",))

    def test_dual_warning_overlap_on_same_segment_corroborates_ban_with_two_ids(self) -> None:
        # Two distinct passages raise on the same segment; their half-open
        # windows overlap [03:30, 05:00). Entry at 04:00 hits the overlap.
        warnings = [
            _warning(
                "WA-A",
                "WS-QINGLONG-MAIN",
                "CAVE-GZ-02",
                "2026-06-15T02:00:00Z",
                "2026-06-15T05:00:00Z",
            ),
            _warning(
                "WA-B",
                "WS-QINGLONG-MAIN",
                "CAVE-GX-05",
                "2026-06-15T03:30:00Z",
                "2026-06-15T06:30:00Z",
            ),
        ]
        route = FloodRerankCandidate(
            "CAVE-PASS", "穿段路线", "stream", 3.2,
            traversed_segments=("WS-QINGLONG-MAIN",),
        )

        res = self.service.rerank(
            [route],
            target_entry_time="2026-06-15T04:00:00Z",
            flood_warnings=warnings,
        )

        self.assertEqual(len(res.excluded), 1)
        ruling = res.excluded[0]
        self.assertEqual(ruling.code, "OVERLAP_FLOOD_WINDOW")
        # The no-entry basis must be traceable to BOTH warnings.
        self.assertEqual(set(ruling.evidence_warning_ids), {"WA-A", "WA-B"})
        adj = res.segment_adjudications[0]
        self.assertEqual(adj.code, "OVERLAP_FLOOD_WINDOW")
        self.assertEqual(adj.start_utc, "2026-06-15T03:30:00Z")
        self.assertEqual(adj.end_utc, "2026-06-15T05:00:00Z")
        conflict = next(c for c in res.overlap_conflicts if c.scope == "segment")
        self.assertEqual(conflict.segment_id, "WS-QINGLONG-MAIN")
        self.assertEqual({conflict.first_window_id, conflict.second_window_id}, {"WA-A", "WA-B"})

    def test_no_dual_evidence_when_entry_outside_overlap_even_if_windows_overlap(self) -> None:
        # Windows overlap [03:30, 05:00), but entry at 02:30 only hits WA-A.
        warnings = [
            _warning("WA-A", "WS-QINGLONG-MAIN", "CAVE-GZ-02",
                     "2026-06-15T02:00:00Z", "2026-06-15T05:00:00Z"),
            _warning("WA-B", "WS-QINGLONG-MAIN", "CAVE-GX-05",
                     "2026-06-15T03:30:00Z", "2026-06-15T06:30:00Z"),
        ]
        route = FloodRerankCandidate(
            "CAVE-PASS", "穿段路线", "stream", 3.2,
            traversed_segments=("WS-QINGLONG-MAIN",),
        )
        res = self.service.rerank(
            [route], "2026-06-15T02:30:00Z", flood_warnings=warnings
        )
        ruling = res.excluded[0]
        self.assertEqual(ruling.code, "SEGMENT_FLOOD_BANNED")
        self.assertEqual(ruling.evidence_warning_ids, ("WA-A",))
        # Overlap conflict is still diagnosed for awareness.
        self.assertTrue(any(c.scope == "segment" for c in res.overlap_conflicts))

    def test_overlap_requires_distinct_source_caves(self) -> None:
        # Same source cave issuing two windows is NOT dual corroboration.
        warnings = [
            _warning("WA-A", "WS-1", "CAVE-X", "2026-06-15T02:00:00Z", "2026-06-15T05:00:00Z"),
            _warning("WA-B", "WS-1", "CAVE-X", "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z"),
        ]
        route = FloodRerankCandidate(
            "C1", "洞", "stream", 2.0,
            traversed_segments=("WS-1",),
        )
        res = self.service.rerank(
            [route], "2026-06-15T04:00:00Z", flood_warnings=warnings
        )
        self.assertEqual(res.excluded[0].code, "SEGMENT_FLOOD_BANNED")

    def test_withdrawn_warning_reopens_passage_and_stale_record_is_ignored(self) -> None:
        raw = [
            # Late-arriving stale revision 1 (lower revision) must never re-ban.
            _warning("WA-01", "WS-1", "CAVE-BRANCH",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z", revision=1),
            # Revision 2 withdraws the warning.
            _warning("WA-01", "WS-1", "CAVE-BRANCH",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z",
                     revision=2, status="withdrawn"),
        ]
        effective, skipped = resolve_effective_warnings(raw)
        self.assertEqual(effective, ())
        self.assertEqual(skipped, ("WA-01",))

        route = FloodRerankCandidate("C1", "支洞", "stream", 2.0, traversed_segments=("WS-1",))
        res = self.service.rerank(
            [route], "2026-06-15T04:00:00Z", flood_warnings=raw
        )
        self.assertEqual(res.excluded, ())
        self.assertEqual([s.cave_id for s in res.surviving], ["C1"])
        self.assertEqual(res.segment_adjudications, ())
        self.assertEqual(res.skipped_warning_ids, ("WA-01",))

    def test_higher_revision_supersedes_older_active_window(self) -> None:
        raw = [
            _warning("WA-01", "WS-1", "CAVE-X",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z", revision=1),
            # Revision 2 narrows the window; the old broad record stays banned power only over old time.
            _warning("WA-01", "WS-1", "CAVE-X",
                     "2026-06-15T05:00:00Z", "2026-06-15T06:00:00Z", revision=2),
        ]
        effective, skipped = resolve_effective_warnings(raw)
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].revision, 2)
        self.assertIn("WA-01", skipped)

        route = FloodRerankCandidate("C1", "洞", "stream", 2.0, traversed_segments=("WS-1",))
        # 04:00 was inside the OLD window but outside the revised one -> allowed.
        res = self.service.rerank([route], "2026-06-15T04:00:00Z", flood_warnings=raw)
        self.assertEqual(res.excluded, ())
        # 05:30 is inside the revised window -> banned under the latest record only.
        res2 = self.service.rerank([route], "2026-06-15T05:30:00Z", flood_warnings=raw)
        self.assertEqual(len(res2.excluded), 1)
        self.assertEqual(res2.excluded[0].evidence_warning_ids, ("WA-01",))

    def test_unordered_revision_input_still_picks_highest(self) -> None:
        raw = [
            _warning("WA-01", "WS-1", "CAVE-X",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z", revision=3),
            _warning("WA-01", "WS-1", "CAVE-X",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z", revision=1),
            _warning("WA-01", "WS-1", "CAVE-X",
                     "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z", revision=2),
        ]
        effective, _ = resolve_effective_warnings(raw)
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].revision, 3)

    def test_invalid_warning_records_raise_coded_errors(self) -> None:
        with self.assertRaises(FloodWindowError) as ctx_id:
            resolve_effective_warnings([{"segment_id": "WS-1", "start_utc": "2026-06-15T03:00:00Z",
                                         "end_utc": "2026-06-15T04:00:00Z"}])
        self.assertEqual(ctx_id.exception.code, "MISSING_WARNING_ID")

        with self.assertRaises(FloodWindowError) as ctx_seg:
            resolve_effective_warnings([{"warning_id": "W1", "start_utc": "2026-06-15T03:00:00Z",
                                         "end_utc": "2026-06-15T04:00:00Z"}])
        self.assertEqual(ctx_seg.exception.code, "MISSING_SEGMENT_ID")

        with self.assertRaises(FloodWindowError) as ctx_rev:
            resolve_effective_warnings([{"warning_id": "W1", "segment_id": "WS-1", "revision": 0,
                                         "start_utc": "2026-06-15T03:00:00Z",
                                         "end_utc": "2026-06-15T04:00:00Z"}])
        self.assertEqual(ctx_rev.exception.code, "INVALID_WARNING_REVISION")

        with self.assertRaises(FloodWindowError) as ctx_status:
            resolve_effective_warnings([{"warning_id": "W1", "segment_id": "WS-1", "status": "draft",
                                         "start_utc": "2026-06-15T03:00:00Z",
                                         "end_utc": "2026-06-15T04:00:00Z"}])
        self.assertEqual(ctx_status.exception.code, "INVALID_WARNING_STATUS")

    def test_cache_separates_effective_warning_sets_by_config_hash(self) -> None:
        route = FloodRerankCandidate("C1", "洞", "stream", 2.0, traversed_segments=("WS-1",))
        warnings = [_warning("WA-01", "WS-1", "CAVE-X",
                             "2026-06-15T03:00:00Z", "2026-06-15T06:00:00Z")]
        r1 = self.service.rerank([route], "2026-06-15T04:00:00Z",
                                 flood_warnings=warnings, config_hash="h1")
        r2 = self.service.rerank([route], "2026-06-15T04:00:00Z",
                                 flood_warnings=warnings, config_hash="h1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(len(r1.excluded), 1)

        # Same call shape but warnings withdrawn -> different cache key, fresh ruling.
        withdrawn = [dict(warnings[0], revision=2, status="withdrawn")]
        r3 = self.service.rerank([route], "2026-06-15T04:00:00Z",
                                 flood_warnings=withdrawn, config_hash="h2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.excluded, ())
        self.assertEqual(r3.skipped_warning_ids, ("WA-01",))


if __name__ == "__main__":
    unittest.main()
