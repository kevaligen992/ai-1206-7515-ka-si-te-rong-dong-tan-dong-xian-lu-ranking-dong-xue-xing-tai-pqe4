"""Integration tests for water-connectivity rulings through the full pipeline,
including warning withdrawal via policy publish and concurrent version pinning."""

from __future__ import annotations

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path

from caving_karst_rank.karst_policy_vault import PublishPolicyRequest
from caving_karst_rank.pipeline import KarstRankPipeline


def _custom_caves() -> list[dict]:
    return [
        {
            "cave_id": "CAVE-BRANCH",
            "name": "燕子沟地下河支洞",
            "morphology": "stream",
            "required_srt": 2,
            "required_waterproof": 7,
            "max_team_size": 10,
            "vertical_depth_m": 40.0,
            "base_match_logit": 2.6,
            "hydro": {
                "flow_m3_s": 1.8, "siphon_level_cm": 100120.0, "turbidity_ntu": 10.0,
                "drip_rate_l_min": 5.0, "water_temp_c": 14.0,
            },
            "traversed_segments": ["WS-YANZIGOU-TRIB"],
            "flood_windows": [],
        },
        {
            "cave_id": "CAVE-UP-DRY",
            "name": "上游干廊（无自身预警）",
            "morphology": "dry_gallery",
            "required_srt": 1,
            "required_waterproof": 2,
            "max_team_size": 16,
            "vertical_depth_m": 18.0,
            "base_match_logit": 2.1,
            "hydro": {
                "flow_m3_s": 0.06, "siphon_level_cm": 100010.0, "turbidity_ntu": 1.5,
                "drip_rate_l_min": 1.0, "water_temp_c": 15.0,
            },
            "traversed_segments": ["WS-YANZIGOU-TRIB"],
            "flood_windows": [],
        },
        {
            "cave_id": "CAVE-MAIN",
            "name": "青龙暗河主水段",
            "morphology": "stream",
            "required_srt": 2,
            "required_waterproof": 7,
            "max_team_size": 10,
            "vertical_depth_m": 45.0,
            "base_match_logit": 2.5,
            "hydro": {
                "flow_m3_s": 2.3, "siphon_level_cm": 100180.0, "turbidity_ntu": 16.0,
                "drip_rate_l_min": 6.0, "water_temp_c": 14.2,
            },
            "traversed_segments": ["WS-QINGLONG-MAIN"],
            "flood_windows": [],
        },
        {
            "cave_id": "CAVE-SAFE",
            "name": "九重天大厅旱段",
            "morphology": "dry_gallery",
            "required_srt": 1,
            "required_waterproof": 2,
            "max_team_size": 16,
            "vertical_depth_m": 20.0,
            "base_match_logit": 1.9,
            "hydro": {
                "flow_m3_s": 0.03, "siphon_level_cm": 100008.0, "turbidity_ntu": 1.0,
                "drip_rate_l_min": 0.6, "water_temp_c": 15.8,
            },
            "traversed_segments": [],
            "flood_windows": [],
        },
    ]


def _brief(target_time: str = "2026-06-15T04:00:00Z", brief_id: str = "BRIEF-HYDRO-1") -> dict:
    return {
        "brief_id": brief_id,
        "raw_text": f"L2 队员6人 IPX7 竖井 水洞 旱洞 垂深200m {target_time}",
    }


def _base_payload() -> dict:
    return {
        "policy_id": "karst-hydro-test",
        "temperature": 1.25,
        "target_slots": 4,
        "sliding_window_size": 3,
        "max_same_morph_in_window": 2,
        "pre_surge_buffer_minutes": 45,
        "morphology_weights": {"shaft": "0.34", "stream": "0.33", "dry_gallery": "0.33"},
        "morphology_bounds": {"shaft": [0, 4], "stream": [0, 4], "dry_gallery": [0, 4]},
        "water_segments": [
            {"segment_id": "WS-YANZIGOU-TRIB", "name": "燕子沟汇流段", "connected_segments": ["WS-QINGLONG-MAIN"]},
            {"segment_id": "WS-QINGLONG-MAIN", "name": "青龙主水段", "connected_segments": ["WS-YANZIGOU-TRIB"]},
        ],
        "flood_warnings": [],
        "global_flood_blackouts": [],
    }


class TestPipelineWaterConnectivity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "hydro.sqlite3"
        self.policy_path = Path(self.tmpdir.name) / "policy.json"
        self.policy_path.write_text(json.dumps(_base_payload()), encoding="utf-8")
        self.caves_path = Path(self.tmpdir.name) / "caves.json"
        self.caves_path.write_text(json.dumps(_custom_caves()), encoding="utf-8")
        self.pipeline = KarstRankPipeline(
            db_path=self.db_path,
            policy_path=self.policy_path,
            caves_path=self.caves_path,
        )

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmpdir.cleanup()

    def _publish(self, payload: dict) -> None:
        active = self.pipeline.active_policy()
        self.pipeline.policy_vault.publish(
            PublishPolicyRequest(expected_version=active.version, payload=payload, note="hydro-update")
        )

    def test_branch_surge_adjudicates_upstream_gallery_off_leaderboard(self) -> None:
        payload = _base_payload()
        payload["flood_warnings"] = [
            {
                "warning_id": "WA-BRANCH-1",
                "segment_id": "WS-YANZIGOU-TRIB",
                "source_cave_id": "CAVE-BRANCH",
                "revision": 1,
                "status": "active",
                "start_utc": "2026-06-15T03:00:00Z",
                "end_utc": "2026-06-15T06:00:00Z",
                "severity": "high",
                "reason": "支洞涨水",
            }
        ]
        self._publish(payload)

        res = self.pipeline.run_ranking(_brief(), raw_caves=_custom_caves())
        final_ids = [row["cave_id"] for row in res["final_schedule"]]
        excluded = {ex["cave_id"]: ex for ex in res["excluded_flood_windows"]}

        # Both the branch and the waiting upstream gallery are ruled out.
        self.assertNotIn("CAVE-BRANCH", final_ids)
        self.assertNotIn("CAVE-UP-DRY", final_ids)
        self.assertIn("CAVE-BRANCH", excluded)
        gallery_ruling = excluded["CAVE-UP-DRY"]
        self.assertEqual(gallery_ruling["scope"], "segment")
        self.assertEqual(gallery_ruling["segment_id"], "WS-YANZIGOU-TRIB")
        self.assertEqual(gallery_ruling["evidence_warning_ids"], ["WA-BRANCH-1"])
        # The untouched cave still makes the leaderboard.
        self.assertIn("CAVE-SAFE", final_ids)
        self.assertEqual(res["effective_warning_ids"], ["WA-BRANCH-1"])

        # Journal records the same policy version/hash as the delivered board.
        journal = self.pipeline.journal_service.list_entries()[-1]
        self.assertEqual(journal.config_hash, res["config_hash"])
        self.assertEqual(journal.payload["policy_version"], res["policy_version"])
        self.assertEqual(journal.payload["effective_warning_ids"], ["WA-BRANCH-1"])
        self.assertEqual(journal.payload["segment_bans"][0]["warning_ids"], ["WA-BRANCH-1"])
        self.assertTrue(self.pipeline.journal_service.verify_integrity().valid)

    def test_warning_withdrawal_via_new_policy_reopens_passage(self) -> None:
        payload = _base_payload()
        payload["flood_warnings"] = [
            {
                "warning_id": "WA-BRANCH-1",
                "segment_id": "WS-YANZIGOU-TRIB",
                "source_cave_id": "CAVE-BRANCH",
                "revision": 1,
                "status": "active",
                "start_utc": "2026-06-15T03:00:00Z",
                "end_utc": "2026-06-15T06:00:00Z",
            }
        ]
        self._publish(payload)
        blocked = self.pipeline.run_ranking(_brief(brief_id="BRIEF-BEFORE-WITHDRAW"), raw_caves=_custom_caves())
        self.assertNotIn("CAVE-UP-DRY", [r["cave_id"] for r in blocked["final_schedule"]])

        # Withdraw through a new policy revision (config_hash changes, caches clear).
        withdrawn_payload = copy.deepcopy(payload)
        withdrawn_payload["flood_warnings"][0]["revision"] = 2
        withdrawn_payload["flood_warnings"][0]["status"] = "withdrawn"
        self._publish(withdrawn_payload)

        reopened = self.pipeline.run_ranking(_brief(brief_id="BRIEF-AFTER-WITHDRAW"), raw_caves=_custom_caves())
        final_ids = [row["cave_id"] for row in reopened["final_schedule"]]
        self.assertIn("CAVE-UP-DRY", final_ids)
        self.assertIn("CAVE-BRANCH", final_ids)
        self.assertEqual(reopened["effective_warning_ids"], [])
        self.assertEqual(reopened["skipped_warning_ids"], ["WA-BRANCH-1"])
        self.assertEqual(reopened["segment_adjudications"], [])

    def test_dual_warning_overlap_published_policy_bans_with_two_evidence_ids(self) -> None:
        payload = _base_payload()
        payload["flood_warnings"] = [
            {
                "warning_id": "WA-MAIN",
                "segment_id": "WS-QINGLONG-MAIN",
                "source_cave_id": "CAVE-MAIN",
                "revision": 1,
                "status": "active",
                "start_utc": "2026-06-15T02:00:00Z",
                "end_utc": "2026-06-15T05:00:00Z",
            },
            {
                "warning_id": "WA-TRIB",
                "segment_id": "WS-QINGLONG-MAIN",
                "source_cave_id": "CAVE-BRANCH",
                "revision": 1,
                "status": "active",
                "start_utc": "2026-06-15T03:30:00Z",
                "end_utc": "2026-06-15T06:30:00Z",
            },
        ]
        self._publish(payload)
        res = self.pipeline.run_ranking(
            _brief(target_time="2026-06-15T04:00:00Z", brief_id="BRIEF-DUAL"),
            raw_caves=_custom_caves(),
        )
        adj = {a["segment_id"]: a for a in res["segment_adjudications"]}
        self.assertEqual(adj["WS-QINGLONG-MAIN"]["code"], "OVERLAP_FLOOD_WINDOW")
        self.assertEqual(
            sorted(adj["WS-QINGLONG-MAIN"]["warning_ids"]),
            ["WA-MAIN", "WA-TRIB"],
        )
        main_ruling = next(ex for ex in res["excluded_flood_windows"] if ex["cave_id"] == "CAVE-MAIN")
        self.assertEqual(set(main_ruling["evidence_warning_ids"]), {"WA-MAIN", "WA-TRIB"})
        # Both warnings remain independently queryable in the delivered payload.
        self.assertEqual(sorted(res["effective_warning_ids"]), ["WA-MAIN", "WA-TRIB"])

    def test_concurrent_policy_swap_pins_ranking_and_journal_to_one_version(self) -> None:
        # v1 carries an active branch warning; v2 withdraws it.
        payload_v1 = _base_payload()
        payload_v1["flood_warnings"] = [
            {
                "warning_id": "WA-BRANCH-1",
                "segment_id": "WS-YANZIGOU-TRIB",
                "source_cave_id": "CAVE-BRANCH",
                "revision": 1,
                "status": "active",
                "start_utc": "2026-06-15T03:00:00Z",
                "end_utc": "2026-06-15T06:00:00Z",
            }
        ]
        self._publish(payload_v1)
        v1_snapshot = self.pipeline.active_policy()
        self.assertEqual(v1_snapshot.version, 2)

        payload_v2 = copy.deepcopy(payload_v1)
        payload_v2["flood_warnings"][0]["revision"] = 2
        payload_v2["flood_warnings"][0]["status"] = "withdrawn"

        barrier = threading.Event()
        observed: dict[str, object] = {}

        def publish_mid_run() -> None:
            barrier.wait(timeout=5)
            self.pipeline.policy_vault.publish(
                PublishPolicyRequest(expected_version=v1_snapshot.version, payload=payload_v2, note="withdraw-mid-run")
            )

        writer = threading.Thread(target=publish_mid_run)
        writer.start()
        try:
            original_journal = self.pipeline.journal_service.record_run

            def _record_run(request_id: str, config_hash: str, payload: dict):
                # Trigger the concurrent publish while the ranking run is in flight.
                barrier.set()
                writer.join(timeout=5)
                observed["active_version_during_journal"] = self.pipeline.active_policy().version
                return original_journal(request_id=request_id, config_hash=config_hash, payload=payload)

            self.pipeline.journal_service.record_run = _record_run  # type: ignore[method-assign]
            res = self.pipeline.run_ranking(
                _brief(brief_id="BRIEF-CONCURRENT"), raw_caves=_custom_caves()
            )
        finally:
            barrier.set()
            writer.join(timeout=5)

        # The active version moved on during the run ...
        self.assertEqual(observed["active_version_during_journal"], 3)
        # ... but the delivered board and its journal entry stay pinned to v2's snapshot.
        self.assertEqual(res["policy_version"], v1_snapshot.version)
        self.assertEqual(res["config_hash"], v1_snapshot.config_hash)
        self.assertNotIn("CAVE-UP-DRY", [r["cave_id"] for r in res["final_schedule"]])
        self.assertEqual(res["effective_warning_ids"], ["WA-BRANCH-1"])

        journal = self.pipeline.journal_service.list_entries()[-1]
        self.assertEqual(journal.config_hash, v1_snapshot.config_hash)
        self.assertEqual(journal.payload["config_hash"], v1_snapshot.config_hash)
        self.assertEqual(journal.payload["policy_version"], v1_snapshot.version)
        self.assertTrue(self.pipeline.journal_service.verify_integrity().valid)

        # A subsequent run observes the new version and reopens the passage.
        next_res = self.pipeline.run_ranking(
            _brief(brief_id="BRIEF-AFTER-SWAP"), raw_caves=_custom_caves()
        )
        self.assertEqual(next_res["policy_version"], 3)
        self.assertIn("CAVE-UP-DRY", [r["cave_id"] for r in next_res["final_schedule"]])
        self.assertEqual(next_res["skipped_warning_ids"], ["WA-BRANCH-1"])


if __name__ == "__main__":
    unittest.main()
