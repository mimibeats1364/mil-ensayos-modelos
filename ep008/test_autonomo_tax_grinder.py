"""python -m unittest test_autonomo_tax_grinder.py: repite la calle y los 1.000 autónomos, y comprueba las cuentas y las cifras del vídeo."""

import unittest

import numpy as np

import autonomo_tax_grinder as m

BASE = {a["parameter"]: a["value"] for a in m.ASSUMPTIONS}


class TaxGrinderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        u = m.draw(m.SEED, m.draws(BASE))
        cls.runs = {k: m.run({**BASE, **extra}, u) for k, extra in {"base": {}, "europa": {"franchise": 1}, "reglas": {"four_rules": 1}}.items()}
        base = cls.runs["base"]
        cls.told = {k: {name: f[1] for name, f in m.trial_facts(r, 0, base).items()} for k, r in cls.runs.items()}
        cls.facts = {k: {name: f[1] for name, f in m.facts(r, base).items()} for k, r in cls.runs.items()}

    def test_the_ledger_closes_to_the_cent(self):
        for run in self.runs.values():
            for w, extra in ((run.log, run.log.life.other), (run.log.street, run.log.street.life.other)):
                open_ = np.arange(1, m.MONTHS + 1)[None, :] <= w.closed[:, None]
                total = w.life.start + w.h["net_in"].sum(1) + (m.cents(extra) * open_).sum(1) - w.h["out"].sum(1) - w.state
                np.testing.assert_allclose(total, w.cash, atol=0.01)

    def test_the_thousand_euros(self):
        g = m.grinder(BASE)
        self.assertAlmostEqual(g["vat"] + g["costs"] + g["quota"] + g["tax"] + g["left"], 1_000, 6)
        self.assertEqual(int(g["left"]), 299)

    def test_the_story_of_the_video(self):
        t = self.told["base"]
        self.assertEqual([t[f"{n}_end"] for n in m.NAMES], [14_200, 29_400, 118_600, -6_400, -21_300])
        self.assertEqual((t["act_signed"], t["project_vat"], t["bulb"], t["bulb_saved"], t["state_total"]), (6_615, 2_940, 4.5, 1.35, 400_500))
        self.assertEqual((self.told["europa"]["jymmy_extra"], self.told["reglas"]["alex_end"]), (13_500, 41_300))

    def test_the_thousand_freelancers(self):
        self.assertEqual([int((self.runs[k].outcome == 2).sum()) for k in self.runs], [103, 52, 34])
        f = self.facts["base"]
        self.assertEqual((f["trouble"], f["stifled"], f["unfair_signed_pct"], f["lost_by_state_pct"]), (220, 56, 80, 43))
        self.assertEqual(self.facts["reglas"]["public_drop_pct"], 14)


if __name__ == "__main__":
    unittest.main()
