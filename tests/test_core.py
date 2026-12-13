import unittest

from eclipse import POLICIES, SCENARIOS, run_benchmark, run_demo, run_scenario
from eclipse.core import run_scenario as core_run_scenario

METRICS = {
    "served", "dropped", "total", "availability", "mean_latency",
    "prep_cost", "wasted_prep", "totality_served", "totality_total",
    "recovery_ticks",
}


class TestApi(unittest.TestCase):
    def test_scenarios_and_policies(self):
        self.assertEqual(
            SCENARIOS,
            ("scheduled_total", "partial_corona", "path_shift",
             "surprise_eclipse", "frequent_eclipses", "long_totality"))
        self.assertEqual(
            POLICIES,
            ("eclipse", "reactive", "static", "eclipse_no_prep"))

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            run_scenario("total_solar_eclipse_of_the_heart")

    def test_result_shape(self):
        result = run_scenario("scheduled_total", seed=1)
        self.assertEqual(result["scenario"], "scheduled_total")
        self.assertEqual(result["seed"], 1)
        self.assertTrue(result["trace_digest"])
        self.assertEqual(set(result["policies"]), set(POLICIES))
        for metrics in result["policies"].values():
            self.assertEqual(set(metrics), METRICS)

    def test_deterministic_per_seed(self):
        self.assertEqual(run_scenario("frequent_eclipses", seed=7),
                         run_scenario("frequent_eclipses", seed=7))

    def test_trace_digest_depends_on_seed_not_policy(self):
        # One digest per run: every policy faced the identical trace.
        # Same seed + same shadow => same digest even when only the
        # forecast differs (scheduled vs path_shift vs surprise share
        # the actual shadow, so their digests must match).
        digests = {run_scenario(s, seed=3)["trace_digest"] for s in
                   ("scheduled_total", "path_shift", "surprise_eclipse")}
        self.assertEqual(len(digests), 1)
        self.assertNotEqual(run_scenario("scheduled_total", seed=3)["trace_digest"],
                            run_scenario("scheduled_total", seed=4)["trace_digest"])

    def test_identical_demand_total_across_policies(self):
        for scenario in SCENARIOS:
            policies = run_scenario(scenario, seed=2)["policies"]
            totals = {m["total"] for m in policies.values()}
            self.assertEqual(len(totals), 1, scenario)


class TestInvariants(unittest.TestCase):
    def test_accounting_invariants_all_scenarios(self):
        for scenario in SCENARIOS:
            for seed in (1, 2, 3):
                policies = run_scenario(scenario, seed=seed)["policies"]
                for name, m in policies.items():
                    with self.subTest(scenario=scenario, seed=seed, policy=name):
                        self.assertAlmostEqual(
                            m["served"] + m["dropped"], m["total"], places=5)
                        self.assertGreaterEqual(m["availability"], 0.0)
                        self.assertLessEqual(m["availability"], 1.0)
                        self.assertAlmostEqual(
                            m["availability"], m["served"] / m["total"],
                            places=5)
                        self.assertGreaterEqual(m["mean_latency"], 1.0)
                        self.assertGreaterEqual(m["prep_cost"], 0.0)
                        self.assertGreaterEqual(m["wasted_prep"], 0.0)
                        self.assertLessEqual(m["wasted_prep"],
                                             m["prep_cost"] + 1e-9)
                        self.assertLessEqual(m["totality_served"],
                                             m["totality_total"] + 1e-9)
                        self.assertGreaterEqual(m["recovery_ticks"], 0)

    def test_static_pays_no_prep(self):
        for scenario in SCENARIOS:
            m = run_scenario(scenario)["policies"]["static"]
            self.assertEqual(m["prep_cost"], 0.0)
            self.assertEqual(m["wasted_prep"], 0.0)

    def test_partial_corona_has_no_totality(self):
        for m in run_scenario("partial_corona")["policies"].values():
            self.assertEqual(m["totality_total"], 0.0)
            self.assertEqual(m["totality_served"], 0.0)


class TestHonestStory(unittest.TestCase):
    """The benchmark must tell the truth, including eclipse's losses."""

    @classmethod
    def setUpClass(cls):
        cls.bench = run_benchmark()["scenarios"]

    def avail(self, scenario, policy):
        return self.bench[scenario][policy]["availability"]

    def test_eclipse_wins_scheduled(self):
        self.assertGreater(self.avail("scheduled_total", "eclipse"),
                           self.avail("scheduled_total", "reactive"))
        self.assertGreater(self.avail("scheduled_total", "reactive"),
                           self.avail("scheduled_total", "static"))

    def test_ablation_between_reactive_and_eclipse_when_scheduled(self):
        # Routing without prep beats lagged failover but cannot match
        # pre-warmed capacity; it is also much cheaper than prep.
        self.assertGreaterEqual(
            self.avail("scheduled_total", "eclipse_no_prep"),
            self.avail("scheduled_total", "reactive"))
        self.assertLessEqual(
            self.avail("scheduled_total", "eclipse_no_prep"),
            self.avail("scheduled_total", "eclipse"))
        self.assertLess(
            self.bench["scheduled_total"]["eclipse_no_prep"]["prep_cost"],
            self.bench["scheduled_total"]["eclipse"]["prep_cost"])

    def test_path_shift_prep_wasted_and_eclipse_loses(self):
        eclipse = self.bench["path_shift"]["eclipse"]
        scheduled = self.bench["scheduled_total"]["eclipse"]
        self.assertLess(self.avail("path_shift", "eclipse"),
                        self.avail("path_shift", "reactive"))
        # Same prep bill as the scheduled case, most of it wasted.
        self.assertAlmostEqual(eclipse["prep_cost"],
                               scheduled["prep_cost"], places=5)
        self.assertGreater(eclipse["wasted_prep"],
                           scheduled["wasted_prep"])
        self.assertGreater(eclipse["wasted_prep"],
                           0.75 * eclipse["prep_cost"])

    def test_surprise_eclipse_no_benefit(self):
        self.assertLessEqual(self.avail("surprise_eclipse", "eclipse"),
                             self.avail("surprise_eclipse", "reactive"))
        # ...and it still pays for emergency preparation.
        self.assertGreater(
            self.bench["surprise_eclipse"]["eclipse"]["prep_cost"],
            self.bench["surprise_eclipse"]["reactive"]["prep_cost"])

    def test_partial_corona_prep_is_overkill(self):
        # Corona partial service + routing already suffices; eclipse
        # gains ~nothing over the no-prep ablation but pays far more.
        gain = (self.avail("partial_corona", "eclipse")
                - self.avail("partial_corona", "eclipse_no_prep"))
        self.assertLess(gain, 0.005)
        self.assertGreater(
            self.bench["partial_corona"]["eclipse"]["prep_cost"],
            5 * self.bench["partial_corona"]["eclipse_no_prep"]["prep_cost"])

    def test_frequent_and_long_prep_cost_scales(self):
        self.assertGreater(self.avail("frequent_eclipses", "eclipse"),
                           self.avail("frequent_eclipses", "reactive"))
        self.assertGreater(
            self.bench["frequent_eclipses"]["eclipse"]["prep_cost"],
            self.bench["scheduled_total"]["eclipse"]["prep_cost"])
        self.assertGreater(self.avail("long_totality", "eclipse"),
                           self.avail("long_totality", "reactive"))
        self.assertGreater(
            self.bench["long_totality"]["eclipse"]["prep_cost"],
            self.bench["scheduled_total"]["eclipse"]["prep_cost"])

    def test_totality_availability_scheduled(self):
        eclipse = self.bench["scheduled_total"]["eclipse"]
        static = self.bench["scheduled_total"]["static"]
        self.assertGreater(
            eclipse["totality_served"] / eclipse["totality_total"], 0.99)
        self.assertLess(
            static["totality_served"] / static["totality_total"], 0.65)


class TestBenchmarkAndDemo(unittest.TestCase):
    def test_benchmark_shape_and_means(self):
        bench = run_benchmark(seeds=(1, 2))
        self.assertEqual(bench["seeds"], [1, 2])
        self.assertEqual(set(bench["scenarios"]), set(SCENARIOS))
        for policies in bench["scenarios"].values():
            self.assertEqual(set(policies), set(POLICIES))
            for metrics in policies.values():
                self.assertEqual(set(metrics), METRICS)
        # Mean availability is the mean of the per-seed values.
        expected = sum(
            core_run_scenario("scheduled_total", seed=s)
            ["policies"]["eclipse"]["availability"] for s in (1, 2)) / 2
        self.assertAlmostEqual(
            bench["scenarios"]["scheduled_total"]["eclipse"]["availability"],
            expected, places=5)

    def test_benchmark_rejects_empty_seeds(self):
        with self.assertRaises(ValueError):
            run_benchmark(seeds=())

    def test_demo_shape(self):
        demo = run_demo()
        self.assertEqual(demo["seed"], 1)
        self.assertEqual(set(demo["scenarios"]), set(SCENARIOS))
        for policies in demo["scenarios"].values():
            self.assertEqual(set(policies), set(POLICIES))
            for summary in policies.values():
                self.assertEqual(
                    set(summary),
                    {"availability", "prep_cost", "wasted_prep"})


if __name__ == "__main__":
    unittest.main()
