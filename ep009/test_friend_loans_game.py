"""python -m unittest test_friend_loans_game.py: repite los 1.000 grupos y comprueba las cuentas y las cifras del vídeo."""

import json
import re
import unittest
from pathlib import Path

import friend_loans_game as m

BASE = {a["parameter"]: a["value"] for a in m.ASSUMPTIONS}


class FriendLoansTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u = m.draw(m.SEED, m.draws(BASE))
        cls.runs = {"base": m.run(BASE, cls.u)} | {k: m.run({**BASE, **extra}, cls.u) for k, _, extra in m.VARIANTS}
        cls.facts = {k: {name: f[1] for name, f in m.facts(r, cls.runs["base"]).items()} for k, r in cls.runs.items()}

    def test_every_euro_is_accounted_for(self):
        for r in self.runs.values():
            w = r.log
            self.assertGreaterEqual(float((w.granted * BASE["loan"] - w.paid - w.owed).min()), -1e-6)
            self.assertTrue((w.paid[~w.granted] == 0).all())

    def test_the_numbers_of_the_video(self):
        f = self.facts["base"]
        self.assertEqual([f[f"{n}_dia365"] for n in m.NAMES], [951, 388, 456, 58])
        self.assertEqual((f["euros_perdidos_totales_media"], f["amistades_rotas_media_de_4"], f["impago_pct"]), (1_580, 1.8, 54))
        self.assertEqual((f["backfire_reclamacion_publica_pct"], f["dia_critico_silencio"]), (70, 59))
        self.assertEqual((self.facts["multa"]["delta_dias_penalizacion_barata"], self.facts["quita"]["reincidencia_tras_quita_50pct"]), (7, 64))
        self.assertEqual((self.facts["fechas"]["cobro_regla_3_fechas_pct"], self.facts["fechas"]["amistad_salvada_regla_pct"]), (87, 95))

    def test_the_web_page_shows_the_same_table(self):
        page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
        table = json.loads(re.search(r'<script id="tabla" type="application/json">(.*?)</script>', page, re.S)[1])
        self.assertEqual(table, m.risk_table(BASE, self.u))


if __name__ == "__main__":
    unittest.main()
