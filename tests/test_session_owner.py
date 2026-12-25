"""Offline stdlib tests for physical-session owner isolation in session_files."""

from __future__ import annotations

import os
import pathlib
import stat
import tempfile
import threading
import unittest

import session_files


class TestSessionOwnerIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_owner_")
        self.addCleanup(self._tmp.cleanup)
        self.home = os.path.join(self._tmp.name, "home")
        os.makedirs(self.home, mode=0o700, exist_ok=True)

    def _session_dir(self, session_id: str) -> pathlib.Path:
        return pathlib.Path(self.home) / "context-compiler" / "sessions" / session_id

    def _snapshot_dir(self, sdir: pathlib.Path) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(sdir.iterdir())}

    def test_foreign_writer_rejected_for_identical_and_differing_level_sets(self) -> None:
        """Different user B on same home/session must not replace or unlink owner A's files."""
        sid = "sess_owner_shared_01"
        scope_a: session_files.Scope = (self.home, "user:alice", sid)
        scope_b: session_files.Scope = (self.home, "user:bob", sid)
        sdir = self._session_dir(sid)

        a_levels = {"l0": "alice_l0_fact", "l1": "alice_l1_fact"}
        session_files.save(scope_a, a_levels)
        before = self._snapshot_dir(sdir)
        self.assertEqual(set(before.keys()), {"l0", "l1"})
        self.assertEqual(session_files.load(scope_b), {})

        attempts = [
            ("identical_levels", {"l0": "bob_l0", "l1": "bob_l1"}),
            ("subset_stale_unlink", {"l1": "bob_only_l1"}),
            ("disjoint_stale_unlink", {"l2": "bob_only_l2"}),
            ("superset_levels", {"l0": "bob_0", "l1": "bob_1", "l2": "bob_2"}),
        ]
        for label, b_levels in attempts:
            with self.subTest(case=label):
                session_files.save(scope_b, b_levels)
                self.assertEqual(self._snapshot_dir(sdir), before)
                fresh_a: session_files.Scope = (self.home, "user:alice", sid)
                fresh_b: session_files.Scope = (self.home, "user:bob", sid)
                self.assertEqual(session_files.load(fresh_a), a_levels)
                self.assertEqual(session_files.load(fresh_b), {})

    def test_invalid_and_mixed_generations_rejected_before_mutation(self) -> None:
        """Malformed, swapped, mixed-owner, and foreign-mixed generations are rejected before mutation."""
        # 1. Truncated/malformed file alongside valid file rejected for both A and B
        with self.subTest(case="truncated_malformed"):
            sid = "sess_invalid_trunc"
            scope_a: session_files.Scope = (self.home, "user:alice", sid)
            scope_b: session_files.Scope = (self.home, "user:bob", sid)
            sdir = self._session_dir(sid)
            session_files.save(scope_a, {"l0": "alice_0", "l1": "alice_1"})
            raw_l1 = (sdir / "l1").read_bytes()
            (sdir / "l1").write_bytes(raw_l1[: len(raw_l1) // 2])
            os.chmod(sdir / "l1", 0o600)
            before = self._snapshot_dir(sdir)
            self.assertEqual(session_files.load(scope_a), {})
            self.assertEqual(session_files.load(scope_b), {})

            session_files.save(scope_a, {"l0": "alice_overwrite"})
            self.assertEqual(self._snapshot_dir(sdir), before)
            session_files.save(scope_b, {"l2": "bob_overwrite"})
            self.assertEqual(self._snapshot_dir(sdir), before)

        # 2. Swapped level file (l1 bytes placed at l0) rejected before mutation
        with self.subTest(case="swapped_level_invalid"):
            sid = "sess_invalid_swapped"
            scope_a: session_files.Scope = (self.home, "user:alice", sid)
            sdir = self._session_dir(sid)
            session_files.save(scope_a, {"l1": "alice_l1_only"})
            raw_l1 = (sdir / "l1").read_bytes()
            (sdir / "l0").write_bytes(raw_l1)
            os.chmod(sdir / "l0", 0o600)
            (sdir / "l1").unlink()
            before = self._snapshot_dir(sdir)
            self.assertEqual(session_files.load(scope_a), {})

            session_files.save(scope_a, {"l1": "alice_replace"})
            self.assertEqual(self._snapshot_dir(sdir), before)

        # 3. Mixed-owner generation (authentic l0 from A + authentic l1 from B) rejected for A, B, and C
        with self.subTest(case="mixed_owner_generation"):
            sid = "sess_mixed_owners"
            scope_a: session_files.Scope = (self.home, "user:alice", sid)
            scope_b: session_files.Scope = (self.home, "user:bob", sid)
            scope_c: session_files.Scope = (self.home, "user:charlie", sid)
            sdir = self._session_dir(sid)

            session_files.save(scope_a, {"l0": "alice_0", "l1": "alice_1"})
            raw_a_l0 = (sdir / "l0").read_bytes()
            (sdir / "l0").unlink()
            (sdir / "l1").unlink()

            session_files.save(scope_b, {"l0": "bob_0", "l1": "bob_1"})
            (sdir / "l0").write_bytes(raw_a_l0)
            os.chmod(sdir / "l0", 0o600)
            before = self._snapshot_dir(sdir)
            self.assertEqual(session_files.load(scope_a), {})
            self.assertEqual(session_files.load(scope_b), {})

            session_files.save(scope_a, {"l0": "alice_takeover"})
            self.assertEqual(self._snapshot_dir(sdir), before)
            session_files.save(scope_b, {"l1": "bob_takeover"})
            self.assertEqual(self._snapshot_dir(sdir), before)
            session_files.save(scope_c, {"l2": "charlie_takeover"})
            self.assertEqual(self._snapshot_dir(sdir), before)

        # 4. Foreign mixed generation (A's l0 gen1 + A's l1 gen2) rejected when B attempts save
        with self.subTest(case="foreign_mixed_generation"):
            sid = "sess_foreign_mixed"
            scope_a: session_files.Scope = (self.home, "user:alice", sid)
            scope_b: session_files.Scope = (self.home, "user:bob", sid)
            sdir = self._session_dir(sid)

            session_files.save(scope_a, {"l0": "a_g1_0", "l1": "a_g1_1"})
            raw_g1_l0 = (sdir / "l0").read_bytes()
            session_files.save(scope_a, {"l0": "a_g2_0", "l1": "a_g2_1"})
            (sdir / "l0").write_bytes(raw_g1_l0)
            os.chmod(sdir / "l0", 0o600)
            before = self._snapshot_dir(sdir)
            self.assertEqual(session_files.load(scope_a), {})
            self.assertEqual(session_files.load(scope_b), {})

            session_files.save(scope_b, {"l2": "bob_takeover"})
            self.assertEqual(self._snapshot_dir(sdir), before)

    def test_legitimate_same_owner_updates_and_stale_cleanup(self) -> None:
        """Legitimate owner can initialize, skip unchanged writes, expand, shrink, and switch levels."""
        sid = "sess_same_owner_01"
        scope_a: session_files.Scope = (self.home, "user:alice", sid)
        sdir = self._session_dir(sid)

        v1 = {"l0": "v1_l0", "l1": "v1_l1"}
        session_files.save(scope_a, v1)
        self.assertEqual({p.name for p in sdir.iterdir()}, {"l0", "l1"})
        self.assertEqual(stat.S_IMODE(sdir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((sdir / "l0").stat().st_mode), 0o600)
        self.assertEqual(session_files.load((self.home, "user:alice", sid)), v1)

        # Unchanged save keeps exact bytes (same generation, no rewrite)
        snap_v1 = self._snapshot_dir(sdir)
        session_files.save((self.home, "user:alice", sid), v1)
        self.assertEqual(self._snapshot_dir(sdir), snap_v1)

        # Expand to all three levels
        v2 = {"l0": "v2_l0", "l1": "v2_l1", "l2": "v2_l2"}
        session_files.save((self.home, "user:alice", sid), v2)
        self.assertEqual({p.name for p in sdir.iterdir()}, {"l0", "l1", "l2"})
        self.assertEqual(session_files.load((self.home, "user:alice", sid)), v2)

        # Shrink to single level (stale l0 and l1 unlinked)
        v3 = {"l2": "v3_l2"}
        session_files.save((self.home, "user:alice", sid), v3)
        self.assertEqual({p.name for p in sdir.iterdir()}, {"l2"})
        self.assertEqual(session_files.load((self.home, "user:alice", sid)), v3)

        # Disjoint level switch (stale l2 unlinked)
        v4 = {"l0": "v4_l0"}
        session_files.save((self.home, "user:alice", sid), v4)
        self.assertEqual({p.name for p in sdir.iterdir()}, {"l0"})
        self.assertEqual(session_files.load((self.home, "user:alice", sid)), v4)

    def test_independent_racing_writers_with_barrier(self) -> None:
        """Concurrent writers on the same physical session serialize cleanly with one winner."""
        for round_idx in range(10):
            sid = f"sess_race_{round_idx}"
            sdir = self._session_dir(sid)
            writers: list[tuple[session_files.Scope, dict[str, str]]] = [
                ((self.home, "user:w0", sid), {"l0": f"w0_0_{round_idx}", "l1": f"w0_1_{round_idx}"}),
                ((self.home, "user:w1", sid), {"l1": f"w1_1_{round_idx}", "l2": f"w1_2_{round_idx}"}),
                ((self.home, "user:w2", sid), {"l0": f"w2_0_{round_idx}", "l2": f"w2_2_{round_idx}"}),
                (
                    (self.home, "user:w3", sid),
                    {"l0": f"w3_0_{round_idx}", "l1": f"w3_1_{round_idx}", "l2": f"w3_2_{round_idx}"},
                ),
            ]

            # Wave 1: cold-start race among independent owners
            barrier1 = threading.Barrier(len(writers), timeout=5.0)
            errors: list[BaseException] = []
            err_lock = threading.Lock()

            def _run_save(
                b: threading.Barrier, scope: session_files.Scope, levels: dict[str, str]
            ) -> None:
                try:
                    b.wait()
                    session_files.save(scope, levels)
                except BaseException as exc:  # pragma: no cover - surfaced by assertion
                    with err_lock:
                        errors.append(exc)

            threads = [
                threading.Thread(target=_run_save, args=(barrier1, sc, lvls))
                for sc, lvls in writers
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])

            names = {p.name for p in sdir.iterdir()}
            self.assertTrue(names and names.issubset({"l0", "l1", "l2"}))

            winners = []
            for sc, lvls in writers:
                loaded = session_files.load((sc[0], sc[1], sc[2]))
                if loaded:
                    self.assertEqual(loaded, lvls)
                    winners.append((sc, lvls))
            self.assertEqual(len(winners), 1)
            winner_scope, winner_levels = winners[0]
            losers = [(sc, lvls) for sc, lvls in writers if sc != winner_scope]
            before_storm = self._snapshot_dir(sdir)

            # Wave 2: all losing writers race simultaneously against established owner
            barrier2 = threading.Barrier(len(losers), timeout=5.0)
            storm_threads = [
                threading.Thread(
                    target=_run_save,
                    args=(barrier2, sc, {"l2": f"loser_storm_{sc[1]}_{round_idx}"}),
                )
                for sc, _lvls in losers
            ]
            for t in storm_threads:
                t.start()
            for t in storm_threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(self._snapshot_dir(sdir), before_storm)
            self.assertEqual(session_files.load(winner_scope), winner_levels)

            # Wave 3: legitimate winner update races concurrently with losing writers
            winner_v2 = {"l1": f"winner_updated_{round_idx}"}
            barrier3 = threading.Barrier(len(writers), timeout=5.0)
            wave3_threads = [
                threading.Thread(target=_run_save, args=(barrier3, winner_scope, winner_v2))
            ] + [
                threading.Thread(
                    target=_run_save,
                    args=(barrier3, sc, {"l0": f"loser_w3_{sc[1]}_{round_idx}"}),
                )
                for sc, _lvls in losers
            ]
            for t in wave3_threads:
                t.start()
            for t in wave3_threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual({p.name for p in sdir.iterdir()}, {"l1"})
            self.assertEqual(session_files.load(winner_scope), winner_v2)
            for sc, _lvls in losers:
                self.assertEqual(session_files.load(sc), {})


if __name__ == "__main__":
    unittest.main()
