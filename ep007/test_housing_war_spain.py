"""python -m unittest test_housing_war_spain.py: repite los 1.000 barrios y comprueba las cuentas y las cifras del vídeo."""

import unittest

import numpy as np

import housing_war_spain as m

BASE = {a["parameter"]: a["value"] for a in m.ASSUMPTIONS}


class HousingWarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        u = m.draw(m.SEED, m.draws(BASE))
        cls.runs = {k: m.run({**BASE, **extra}, u) for k, extra in {"base": {}, "clon": {"shocks": 0}, "llaves": {"two_keys": 1}}.items()}
        base = cls.runs["base"]
        cls.told = {k: {name: f[1] for name, f in m.trial_facts(r, 0, base).items()} for k, r in cls.runs.items()}
        cls.facts = {name: f[1] for name, f in m.facts(base, base).items()}

    def test_the_ledger_closes_to_the_cent(self):
        for run in self.runs.values():
            h = run.log.h
            cents = {k: np.rint(100 * h[k]) for k in ("income", "cost", "tax", "flow")}
            np.testing.assert_array_equal(cents["income"] - cents["cost"] - cents["tax"], cents["flow"])

    def test_the_story_of_the_video(self):
        t = self.told["base"]
        self.assertEqual([t[f"{n}_end"] for n in m.NAMES], [41_800, 196_400, 1_284_000, 412_500, -14_200])
        self.assertEqual((t["waiting"], t["exits"], t["burnt"], t["dark_pct"], t["billed"]), (412, 614, 390, 42, sum(m.BILLS.values())))
        k = self.told["llaves"]
        self.assertEqual((k["rent_end"], k["waiting"], k["rodrigo_dark"]), (710, 67, 0))

    def test_the_thousand_streets(self):
        f = self.facts
        self.assertEqual((f["cap_supply_loss"], f["speculative_collapse"], f["legal_fear_empty"], f["ruben_wins"]), (45, 821, 47, 389))
        self.assertEqual(sum(f[f"{n}_wins"] for n in m.NAMES) + f["nobody_wins"], m.TRIALS)


if __name__ == "__main__":
    unittest.main()
