import unittest

from role_assignment import RoleCandidate, assign_roles


def candidate(device_id, roles, **kwargs):
    return RoleCandidate(device_id, frozenset(roles), **kwargs)


class RoleAssignmentTests(unittest.TestCase):
    def test_ranks_roles_from_measured_speed_and_latency(self):
        result = assign_roles(
            [
                candidate("pc", {"coordinator", "target"}, available_mib=8000, target_tok_per_second=1.0, coordinator_rtt_ms=8),
                candidate("linux", {"coordinator", "target"}, available_mib=16000, target_tok_per_second=2.0, coordinator_rtt_ms=20),
                candidate("s23", {"draft"}, available_mib=4000, draft_tok_per_second=7.0, coordinator_rtt_ms=4),
                candidate("s10", {"standby"}, available_mib=3000),
            ],
            target_required_mib=1000,
            draft_required_mib=500,
            require_draft=True,
        )
        self.assertEqual(result.coordinator, "pc")
        self.assertEqual(result.target_workers, ("linux",))
        self.assertEqual(result.draft_worker, "s23")
        self.assertEqual(result.standby_workers, ("s10",))

    def test_memory_budget_and_draft_gate_are_explicit(self):
        result = assign_roles(
            [candidate("phone", {"draft", "target"}, available_mib=200, draft_tok_per_second=20)],
            target_required_mib=1000,
            draft_required_mib=500,
            require_draft=True,
            min_draft_speed_ratio=2,
            target_baseline_tok_per_second=5,
        )
        self.assertIsNone(result.draft_worker)
        self.assertEqual(result.rejected["draft"], "no candidate passes draft speed and memory requirements")
        self.assertEqual(result.rejected["target"], "no candidate satisfies role and memory requirements")

    def test_hybrid_is_required_to_share_coordinator_and_draft(self):
        row = candidate("linux", {"hybrid", "coordinator", "draft"}, available_mib=8000, draft_tok_per_second=10)
        separate = assign_roles([row], draft_required_mib=500, require_draft=True)
        self.assertIsNone(separate.draft_worker)
        hybrid = assign_roles([row], draft_required_mib=500, require_draft=True, allow_hybrid=True)
        self.assertEqual(hybrid.coordinator, "linux")
        self.assertEqual(hybrid.draft_worker, "linux")

    def test_unreliable_candidate_is_rejected(self):
        result = assign_roles(
            [candidate("bad", {"coordinator", "target"}, available_mib=8000, reliability=0)],
            target_required_mib=1000,
        )
        self.assertIsNone(result.coordinator)
        self.assertIsNone(result.target_workers[0] if result.target_workers else None)


if __name__ == "__main__":
    unittest.main()
