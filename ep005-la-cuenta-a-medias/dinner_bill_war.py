"""La cuenta a medias: cinco amigos, doce cenas de viernes y cuatro maneras de pagar.

Cada viernes, con la cuenta a medias:
 1. Cada uno pide entre lo de siempre y lo más caro que se atrevería a pedir. Con cinco a la mesa, un plato de más te cuesta la quinta parte.
    Quien sale ganando con el reparto lo va aprendiendo y se acerca al gasto que midieron Gneezy, Haruvy y Yafe (2004) al dividir: un 37 % más.
 2. Quien sale perdiendo se calla hasta que lleva regalado más de su umbral (la desigualdad que duele es la que va en tu contra: Fehr y
    Schmidt, 1999). Desde entonces pide lo más caro para no hacer el primo, y los demás suben la apuesta, viernes a viernes.
 3. Lo que alguien paga de más, quitando una invitación de cortesía, tensa al grupo. Cada tantos euros se parte un hilo: el de los dos a los
    que más ha separado el dinero.
 4. Cuando los que ganan menos se han gastado de más todo lo que aguantan, se plantan delante del camarero: piden poco y no pagan lo de los demás.
    Rubén lo arregla con su tarjeta y cobra a cada bando por privado (el agujero estructural de Burt, 1992): a unos, su plato y una parte de lo
    que se ahorran; a otros, un pelín menos que la menor de sus cuentas. Se calla el descuento de su aplicación.

Las otras reglas, con las mismas cuadrillas: la calculadora (nadie subvenciona a nadie, pero cada noche de auditoría enfría algo: las normas
comunales de Clark y Mills, 1979), el pagador único que cobra por privado todos los viernes, y el Pacto de los 15 Segundos.

La cuadrilla 0 es la del vídeo. No se sortea: lleva todos los valores en su centro. Las otras 999 varían alrededor.
Los precios, los umbrales y los ritmos son las reglas de este tablero, no medidas de cenas de verdad. Solo el 37 % es un dato.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202605
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [0]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "525180615dca150d451ae4632e138053617979bdfb44ddae5b9e8fac9af13437"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "friends", "label": "Amigos en la mesa", "value": 5, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "nights", "label": "Viernes seguidos", "value": 12, "unit": "viernes", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "split_pull", "label": "Cuánto más se pide al dividir la cuenta", "value": 37, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "gap", "label": "Cuánto se parecen los gustos: 1, como en el vídeo; 0, todos piden lo mismo", "value": 1, "unit": "veces", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "learning", "label": "Cuánto se acercan cada viernes a ese gasto quienes salen ganando", "value": 0.095, "unit": "por viernes", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "threshold", "label": "Euros regalados con los que un ahorrador se cansa de hacer el primo", "value": 40, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "spite", "label": "Cuánto suben los demás la apuesta cada viernes de guerra", "value": 0.15, "unit": "por viernes", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "wallet", "label": "Euros gastados de más con los que un ahorrador se planta", "value": 275, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "courtesy", "label": "Euros por noche que se invitan sin que a nadie le duela", "value": 5, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "toughness", "label": "Euros de tensión que aguanta cada hilo", "value": 19.5, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "spread", "label": "Cuánto varía lo que pide cada uno entre cuadrillas", "value": 0.25, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "discount", "label": "Descuento de la reserva en la aplicación", "value": 0.3, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "undiscounted", "label": "Parte de la cuenta que no lleva descuento", "value": 0.12, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "bite", "label": "Parte de lo que se ahorran que el mediador se queda", "value": 0.45, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "shave", "label": "Cuánto les perdona a los que más han pedido", "value": 0.03, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "seen", "label": "Probabilidad de que alguien vea el resguardo", "value": 0.6, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "audit", "label": "Cuánto enfría cada noche de calculadora", "value": 0.3, "unit": "tanto por uno", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "notice", "label": "Probabilidad de pillar cada noche a quien cobra a ciegas", "value": 0.12, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "slip", "label": "Probabilidad de que una noche alguien se salte el pacto", "value": 0.1, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "centre_cap", "label": "Tope por cabeza del centro, con el pacto", "value": 6, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "rule", "label": "Regla de la cuenta: 0 a medias, 1 calculadora, 2 cobro a ciegas, 3 pacto", "value": 0, "unit": "regla", "integer": True, "bounds": None, "stressed": False},
]
COUNTRIES = [

]


@dataclass
class Run:
    outcome: np.ndarray  # índice en OUTCOMES, uno por ensayo
    metric: np.ndarray  # medida del histograma, una por ensayo
    settled: np.ndarray  # paso desde el que el resultado ya no cambia
    steps: int
    log: Any  # lo que necesiten events() y facts()
    clear: np.ndarray | None = None  # ensayos que se entienden de un vistazo: solo esos se enseñan de cerca


def settled_step(outcome_by_step: np.ndarray) -> np.ndarray:
    """Primer paso (columna) desde el que cada ensayo (fila) conserva su resultado final."""
    differs = outcome_by_step != outcome_by_step[:, -1:]
    last = outcome_by_step.shape[1] - np.argmax(differs[:, ::-1], axis=1)
    return np.where(differs.any(axis=1), last, 0)


# ---------- El modelo ----------

from itertools import combinations
from types import SimpleNamespace



NAMES = ("alex", "jymmy", "ruben", "rodrigo", "nacho")
ALEX, JYMMY, RUBEN, RODRIGO, NACHO = range(5)
SAVERS, SPENDERS = [ALEX, JYMMY], [RODRIGO, NACHO]
LINKS = tuple(combinations(range(5), 2))
USUAL = np.array([14.0, 19.0, 36.0, 54.0, 38.0])  # lo que pide cada uno el primer viernes; lo de Nacho incluye el centro
FEAST = np.array([44.0, 47.0, 62.0, 81.0, 70.0])  # lo más caro que se atrevería a pedir
STAND = np.array([16.0, 21.0]) / USUAL[SAVERS]  # lo que piden Alex y Jymmy la noche que se plantan, frente a lo de siempre
CENTRE = 20.0  # lo que vale el centro que pide Nacho sin votar
VAT = 0.10  # el IVA de la hostelería, que va dentro del precio
WHOLE = 7  # hilos que hacen falta para decir que la cuadrilla sigue unida
SPIRAL = slice(3, 9)  # los viernes del cuatro al nueve
ONCE, NIGHTLY = 11, 2  # números al azar: por cuadrilla y por viernes
HALVES, CALCULATOR, SECRET, PACT = range(4)

PARAMETERS = (
    "friends", "nights", "split_pull", "gap", "learning", "threshold", "spite", "wallet", "courtesy", "toughness", "spread",
    "discount", "undiscounted", "bite", "shave", "seen", "audit", "notice", "slip", "centre_cap", "rule",
)
OUTCOMES = (("rota", "La cuadrilla se rompe", "breaks"), ("unida", "La cuadrilla sigue unida", "cooperates"))
METRIC = ("Lo que gasta de más la cuadrilla en doce viernes", "€")
CLAIM = ("Partir siempre la cuenta a medias rompe a la gran mayoría de las cuadrillas que piden cosas muy distintas", "rota", (80, 100))
COUNTRY = None
VARIANTS = (
    ("calculadora", "Calculadora, croqueta a croqueta", {"rule": CALCULATOR}),
    ("privado", "Paga uno y cobra por privado, sin foto", {"rule": SECRET}),
    ("pacto", "El Pacto de los 15 Segundos", {"rule": PACT}),
    ("parecidos", "A medias, pero todos piden parecido", {"gap": 0.1}),
)


def draws(p: dict) -> int:
    return ONCE + p["nights"] * NIGHTLY


def euros(x: np.ndarray) -> np.ndarray:
    """La carta va en euros enteros."""
    return np.floor(x + 0.5)


def mediate(orders: np.ndarray, discount: np.ndarray, p: dict) -> SimpleNamespace:
    """Uno paga con su tarjeta y cobra a los otros cuatro por privado. Una fila por mesa; todo en euros."""
    total = orders.sum(1)
    split = total / 5  # lo que cada uno teme pagar
    saved = np.maximum(split[:, None] - orders[:, SAVERS], 0).min(1)
    charges = np.zeros_like(orders)
    charges[:, SAVERS] = orders[:, SAVERS] + euros(p["bite"] * saved)[:, None]
    charges[:, SPENDERS] = euros((1 - p["shave"]) * orders[:, SPENDERS].min(1))[:, None]
    off = np.round(discount * (total - np.round(p["undiscounted"] * total)), 2)  # las copas no llevan descuento
    paid = total - off
    collected = charges.sum(1)
    fair = paid * (1 - orders[:, RUBEN] / total)  # lo que les tocaba a los cuatro con el ticket delante
    return SimpleNamespace(total=total, split=split, charges=charges, off=off, paid=paid, collected=collected,
                           cash=collected - paid, vat=np.round(paid * VAT / (1 + VAT), 2), hidden=collected - fair)


def play(p: dict, u: np.ndarray) -> SimpleNamespace:
    n, nights, rule = len(u), p["nights"], p["rule"]
    rows = np.arange(n)
    once, nightly = u[:, :ONCE], u[:, ONCE:].reshape(n, nights, NIGHTLY)
    around = lambda k: 0.5 + once[:, k]  # de la mitad a vez y media, con 1 en el centro  # noqa: E731
    taste = 1 + p["spread"] * (2 * once[:, :5] - 1)
    mean = USUAL.mean()
    usual = euros((mean + p["gap"] * (USUAL - mean)) * taste)
    feast = np.maximum(euros((FEAST - USUAL) * taste + usual), usual + 1)
    stand = euros(usual[:, SAVERS] * STAND)
    threshold, wallet = p["threshold"] * around(5), p["wallet"] * around(6)
    toughness, spite, discount = p["toughness"] * around(7), p["spite"] * around(8), p["discount"] * around(9)
    pull = p["split_pull"] / 100 * USUAL.sum() / (FEAST - USUAL).sum()  # lo lejos que llega quien solo mira el precio

    level = np.zeros((n, 5))  # de lo de siempre (0) a lo más caro (1)
    given = np.zeros((n, 5))  # lo regalado hasta hoy, en neto
    over = np.zeros((n, 5))  # lo gastado de más respecto a pedir y pagar lo de siempre
    apart = np.zeros((n, 5, 5))  # cuánto ha separado el dinero a cada pareja
    strain = np.zeros(n)
    scenes = np.zeros(n)
    alive = np.ones((n, 5, 5), bool) & ~np.eye(5, dtype=bool)
    fed_up = np.zeros((n, 5), bool)
    war = np.zeros(n, bool)
    stood = np.full(n, -1)
    found = np.full(n, -1)
    deal = None
    hidden = np.zeros(n)
    history = {k: np.zeros((n, nights, *s), t) for k, s, t in (("orders", (5,), float), ("pays", (5,), float), ("alive", (5, 5), bool), ("fed_up", (5,), bool))}

    for t in range(nights):
        split_now = (rule == HALVES) & (stood < 0)
        standing = split_now & (over[:, SAVERS].max(1) >= wallet)
        orders = usual.copy()
        if rule == HALVES:
            climbs = split_now[:, None] & ~fed_up
            gains = given < 0
            level = np.where(climbs & gains & ~war[:, None], level + p["learning"] * (pull - level), level)
            level = np.where(climbs & war[:, None], np.minimum(1, level + spite[:, None]), level)
            level[split_now[:, None] & fed_up] = 1
            orders = np.where(split_now[:, None], euros(usual + level * (feast - usual)), usual)
            # la noche del plantón nadie más se corta: Rubén, Rodrigo y Nacho piden como venían pidiendo
            orders[np.ix_(standing, SAVERS)] = stand[standing]
        elif rule == PACT:
            orders[:, NACHO] = np.maximum(orders[:, NACHO] - CENTRE, usual[:, NACHO] * 0.3)
            orders[:, 1:] += p["centre_cap"]  # Alex dice «hoy solo mi plato» y paga cero del centro
        total = orders.sum(1)
        pays = np.where(split_now[:, None], total[:, None] / 5, orders)
        transfer = pays - orders
        strain += np.maximum(transfer - p["courtesy"], 0).sum(1)
        apart += np.abs(transfer[:, :, None] - transfer[:, None, :])

        if rule == HALVES and standing.any():
            m = mediate(orders, discount, p)
            if deal is None:
                deal = SimpleNamespace(**{k: np.zeros_like(v) for k, v in vars(m).items()})
            for k, v in vars(m).items():
                getattr(deal, k)[standing] = v[standing]
            hidden[standing] = m.hidden[standing]
            pays[standing] = m.charges[standing]
            stood[standing] = t + 1
            scenes[standing] += 1  # la escena delante del camarero parte un hilo más
            caught = standing & (once[:, 10] < p["seen"])
            found[caught] = t + 1
        if rule == SECRET:
            m = mediate(orders, discount, p)
            pays = m.charges
            going = found < 0
            pays = np.where(going[:, None], pays, orders)
            hidden += np.where(going, m.hidden, 0)
            found[going & (nightly[:, t, 0] < p["notice"])] = t + 1
        if rule == CALCULATOR:
            strain += 2 * p["audit"] * nightly[:, t, 0] * p["toughness"]
        if rule == PACT:
            scenes += nightly[:, t, 1] < p["slip"]  # alguien se olvida de la foto, o del tope

        broken = np.minimum(10, np.floor(strain / toughness) + scenes).astype(int)
        while (short := np.flatnonzero(10 - alive.sum((1, 2)) // 2 < broken)).size:
            gap = np.where(alive[short], apart[short] + 1e-6, -1).reshape(len(short), 25)
            a, b = np.unravel_index(gap.argmax(1), (5, 5))
            alive[short, a, b] = alive[short, b, a] = False
        caught = np.flatnonzero(found == t + 1)
        alive[caught, RUBEN, :] = alive[caught, :, RUBEN] = False

        given += np.where(split_now[:, None], transfer, 0)
        over += pays - usual
        newly = split_now[:, None] & (given >= threshold[:, None])
        fed_up |= newly
        war |= fed_up.any(1) & split_now
        for key, now in (("orders", orders), ("pays", pays), ("alive", alive), ("fed_up", fed_up)):
            history[key][:, t] = now

    ordered = history["orders"]
    # cada euro de más vale menos cuanto más se sube: el primero, lo que cuesta; al llegar al tirón del reparto, la quinta parte
    climb = np.clip((ordered - usual[:, None]) / (feast - usual)[:, None], 0, None) if rule == HALVES else np.zeros_like(ordered)
    limit = pull / 0.8  # donde un euro más ya no vale nada
    inside = np.minimum(climb, limit)
    worth = (feast - usual)[:, None] * (inside - 0.4 * inside**2 / pull)
    extra = np.maximum(ordered - usual[:, None], 0) if rule == HALVES else np.zeros_like(ordered)
    return SimpleNamespace(
        p=p, usual=usual, feast=feast, history=history, stood=stood, found=found, deal=deal, hidden=hidden, alive=alive,
        live=alive.sum((1, 2)) // 2, bill=ordered.sum(2), plain=usual.sum(1), given=given, extra=extra.sum((1, 2)), waste=(extra - worth).sum((1, 2)),
    )


def run(p: dict, u: np.ndarray) -> Run:
    if p["friends"] != len(NAMES):
        raise SystemExit(f"Este tablero es de {len(NAMES)} amigos")
    u = u.copy()
    u[0] = 0.5  # la cuadrilla del vídeo: todos los valores en su centro
    g = play(p, u)
    live = g.history["alive"].sum((2, 3)) // 2
    outcome = (g.live >= WHOLE).astype(int)
    fell = live < WHOLE
    settled = np.where(outcome == 0, fell.argmax(1) + 1, 0)
    return Run(outcome=outcome, metric=g.extra, settled=settled, steps=p["nights"], log=g)


def reaches_spiral(g: SimpleNamespace) -> bool:
    return g.bill.shape[1] >= SPIRAL.stop


def inflation(g: SimpleNamespace) -> float:
    """Cuánto sube la factura media de las mil cuadrillas, del viernes cuatro al nueve, frente a pedir lo de siempre. En %."""
    return 100 * (float(g.bill[:, SPIRAL].mean()) / float(g.plain.mean()) - 1)


def facts(run: Run, base: Run) -> dict:
    g = run.log
    n = lambda mask: int(np.sum(mask))  # noqa: E731
    out = {
        "friends": ("Amigos en la mesa", g.p["friends"], "amigos"),
        "nights": ("Viernes seguidos", g.p["nights"], "viernes"),
        "crews": ("Cuadrillas simuladas", len(g.live), "cuadrillas"),
        "links": ("Hilos de confianza entre los cinco", len(LINKS), "hilos"),
        "limit": ("Hilos que tiene que conservar una cuadrilla para seguir unida", WHOLE, "hilos"),
        "whole": ("Cuadrillas que siguen unidas tras doce viernes", n(g.live >= WHOLE), "cuadrillas"),
        "broken": ("Cuadrillas rotas tras doce viernes", n(g.live < WHOLE), "cuadrillas"),
        "per_head": ("Gasto medio por persona y viernes", round(float(g.bill.mean()) / 5, 2), "€"),
        "waste": ("Lo que se tira por cuadrilla en doce viernes: lo gastado de más, menos lo que se disfruta", round(float(g.waste.mean())), "€"),
        "extra": ("Lo que gasta de más una cuadrilla en doce viernes", round(float(g.extra.mean())), "€"),
        "stands": ("Cuadrillas en que los ahorradores se plantan", n(g.stood > 0), "cuadrillas"),
    }
    if reaches_spiral(g):
        out["inflation"] = ("Cuánto sube la factura media, del viernes cuatro al nueve", round(inflation(g)), "%")
        out["inflated_head"] = ("Lo que se paga por cabeza, del viernes cuatro al nueve", round(float(g.bill[:, SPIRAL].mean()) / 5), "€")
    if g.p["rule"] == HALVES and (g.stood > 0).any():
        out["hidden"] = ("Lo que cobra de más el mediador opaco en la noche del plantón, de media", round(float(g.hidden[g.stood > 0].mean())), "€")
        out["hidden_p05"] = ("Lo mismo, en las mesas en que menos saca (percentil 5)", round(float(np.quantile(g.hidden[g.stood > 0], 0.05))), "€")
        out["hidden_p95"] = ("Lo mismo, en las mesas en que más saca (percentil 95)", round(float(np.quantile(g.hidden[g.stood > 0], 0.95))), "€")
        out["free_dinner"] = ("Plantones en que el mediador cena gratis o gana dinero, de cada cien", round(100 * float((g.deal.cash[g.stood > 0] >= 0).mean())), "%")
    if g.p["rule"] == SECRET:
        out["hidden_night"] = ("Lo que cobra de más por noche el pagador único, de media", round(float((g.hidden / np.where(g.found > 0, g.found, g.p["nights"])).mean())), "€")
        out["caught"] = ("Cuadrillas en que se le descubre", n(g.found > 0), "cuadrillas")
    return out


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    """La contabilidad de una cuadrilla, al céntimo."""
    g, t = run.log, trial
    orders, pays = g.history["orders"][t], g.history["pays"][t]
    r2 = lambda x: round(float(x), 2)  # noqa: E731
    metric = base.metric
    out = {
        "place": ("Puesto de la cuadrilla entre las mil, por lo que gasta de más", int(round(50 * ((metric < metric[t]).sum() + (metric <= metric[t]).sum()) / len(metric))), "percentil"),
        "live": ("Hilos enteros al final", int(g.live[t]), "hilos"),
        "stood": ("Viernes en que se plantan", int(g.stood[t]), "viernes"),
        "total_1": ("Cuenta del primer viernes", r2(orders[0].sum()), "€"),
        "split_1": ("A medias, el primer viernes", r2(orders[0].sum() / 5), "€"),
        "alex_over_1": ("Lo que Alex paga de más el primer viernes", r2(orders[0].sum() / 5 - orders[0, ALEX]), "€"),
        "alex_over_pct": ("Lo que Alex paga de más el primer viernes, en %", round(100 * float(orders[0].sum() / 5 / orders[0, ALEX] - 1)), "%"),
        "rodrigo_gift_1": ("Lo que le regalan a Rodrigo el primer viernes", r2(orders[0, RODRIGO] - orders[0].sum() / 5), "€"),
    }
    for i, name in enumerate(NAMES):
        out[f"{name}_1"] = (f"Lo que pide {name.capitalize()} el primer viernes", r2(orders[0, i]), "€")
    if len(orders) >= 4 and g.p["rule"] == HALVES:
        out["alex_over_3"] = ("Lo que Alex ha pagado de más en tres viernes", r2((pays[:3, ALEX] - orders[:3, ALEX]).sum()), "€")
        # el viernes cuatro, con lo que pedían los otros antes de contestar: ¿a cuánto sale el agua y a cuánto el solomillo?
        pull = g.p["split_pull"] / 100 * USUAL.sum() / (FEAST - USUAL).sum()
        calm = euros(g.usual[t] + pull * (1 - (1 - g.p["learning"]) ** 3) * (g.feast[t] - g.usual[t]))
        calm[SAVERS] = g.usual[t, SAVERS]
        out["water_4"] = ("A cuánto le sale a Alex pedir agua y hamburguesa el viernes cuatro", r2(calm.sum() / 5), "€")
        out["steak_4"] = ("Y a cuánto, pedir el solomillo", r2((calm.sum() - calm[ALEX] + g.feast[t, ALEX]) / 5), "€")
        for day in (1, 3, 4, 9):
            if day <= len(orders):
                out[f"live_{day}"] = (f"Hilos enteros tras el viernes {day}", int(g.history["alive"][t, day - 1].sum() // 2), "hilos")
                out[f"head_{day}"] = (f"Lo que paga cada uno a medias el viernes {day}", r2(orders[day - 1].sum() / 5), "€")
    if g.stood[t] > 0:
        d, k = g.deal, g.stood[t] - 1
        out |= {
            "bill": ("Cuenta de la carta, la noche del plantón", r2(d.total[t]), "€"),
            "half": ("Y a medias, por cabeza", r2(d.split[t]), "€"),
            "off": ("Descuento de la aplicación de Rubén", r2(d.off[t]), "€"),
            "off_pct": ("Descuento en los platos de carta", round(100 * g.p["discount"]), "%"),
            "paid": ("Cargo real en la tarjeta de Rubén", r2(d.paid[t]), "€"),
            "collected": ("Lo que cobra Rubén con los cuatro Bizums", r2(d.collected[t]), "€"),
            "cash": ("Lo que gana Rubén en efectivo", r2(d.cash[t]), "€"),
            "vat": ("IVA que lleva la factura a nombre de Rubén", r2(d.vat[t]), "€"),
            "hidden": ("Lo que Rubén cobra de más frente a repartir el cargo real", r2(d.hidden[t]), "€"),
            "saver_extra": ("Lo que añade Rubén a cada ahorrador", r2(d.charges[t, ALEX] - orders[k, ALEX]), "€"),
        }
        for i, name in enumerate(NAMES):
            out[f"{name}_10"] = (f"Lo que pide {name.capitalize()} la noche del plantón", r2(orders[k, i]), "€")
            out[f"{name}_bizum"] = (f"El Bizum de {name.capitalize()}", r2(d.charges[t, i]), "€")
    return out


def events(run: Run, trial: int) -> list[dict]:
    g, t = run.log, trial
    cents = lambda row: [round(float(v), 2) for v in row]  # noqa: E731
    lines = [{"kind": "mesa", "names": list(NAMES), "nights": g.p["nights"], "rule": int(g.p["rule"]), "stood": int(g.stood[t]), "found": int(g.found[t]),
              **({"deal": {k: round(float(getattr(g.deal, k)[t]), 2) for k in ("total", "split", "off", "paid", "collected", "cash", "vat")} | {"charges": cents(g.deal.charges[t])}} if g.stood[t] > 0 else {})}]
    for night in range(g.p["nights"]):
        # los hilos, antes del plantón y después: la bandeja parte unos y la escena, otro
        lines.append({"kind": "viernes", "night": night + 1, "orders": cents(g.history["orders"][t, night]), "pays": cents(g.history["pays"][t, night]),
                      "live": [f"{a}{b}" for a, b in LINKS if g.history["alive"][t, night, a, b]], "fedUp": [bool(v) for v in g.history["fed_up"][t, night]]})
    return lines


# ---------- Los mil ensayos y las pruebas ----------

def draw(seed: int, width: int, trials: int = TRIALS) -> np.ndarray:
    """Una fila por ensayo. Pedir más ancho alarga cada secuencia, pero no cambia su principio."""
    children = np.random.SeedSequence(seed).spawn(trials)
    return np.stack([np.random.Generator(np.random.PCG64(c)).random(width) for c in children])


def wilson95(count: int, n: int = TRIALS) -> list[float]:
    z, p = 1.959964, count / n
    d = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    half = (z / d) * math.sqrt((p * (1 - p)) / n + z**2 / (4 * n**2))
    return [abs(round(100 * (mid - half), 1)), round(100 * (mid + half), 1)]


def stressed_value(p: dict, change: float) -> float:
    raw = p["value"] * (1 + change)
    moved = (math.floor(raw) if raw < p["value"] else math.ceil(raw)) if p["integer"] else raw
    return min(max(moved, p["bounds"][0]), p["bounds"][1]) if p["bounds"] else moved


def estimate(count: int) -> dict:
    return {"count": count, "sharePct": count / 10, "ci95Pct": wilson95(count)}


def compute(seed: int, parameters: list[dict], countries: list[dict], chosen: tuple[int, ...] = ()) -> dict:
    """Todo lo que sale en pantalla, sin fechas ni rutas: es lo que se firma con la huella. `chosen`: ensayos que elige quien escribe."""
    model = sys.modules[__name__]  # está en este mismo archivo
    base = {p["parameter"]: p["value"] for p in parameters}
    stress = [(p, c, stressed_value(p, c)) for p in parameters if p["stressed"] for c in (-STRESS, STRESS)]
    variants = getattr(model, "VARIANTS", ())
    settings = [base, *({**base, p["parameter"]: v} for p, _, v in stress)]
    settings += [{**base, model.COUNTRY[0]: c["value"]} for c in countries]
    settings += [{**base, **changes} for _, _, changes in variants]

    widths = [model.draws(s) for s in settings]
    u = draw(seed, max(widths))
    first = model.run(base, u[:, : widths[0]])
    count = lambda run: np.bincount(run.outcome, minlength=len(model.OUTCOMES)).tolist()  # noqa: E731
    told = lambda facts: {k: {"label": label, "value": value, "unit": unit} for k, (label, value, unit) in facts.items()}  # noqa: E731
    measured = lambda run: {"facts": told(model.facts(run, first))} if hasattr(model, "facts") else {}  # noqa: E731

    counts, extras, abroad, changed = [count(first)], [measured(first)], [], []
    for i, (s, w) in enumerate(zip(settings[1:], widths[1:])):
        run = model.run(s, u[:, :w])
        counts.append(count(run))
        extras.append(measured(run) if i >= len(stress) or hasattr(model, "COMPARISON") else {})
        if i >= len(stress):
            (abroad if i < len(stress) + len(countries) else changed).append(run)

    statement, claimed, (low, high) = model.CLAIM
    main = [key for key, _, _ in model.OUTCOMES].index(claimed)
    holds = lambda e: e["ci95Pct"][0] >= low and e["ci95Pct"][1] <= high  # noqa: E731
    main_estimate = estimate(counts[0][main])
    if not holds(main_estimate):
        raise SystemExit(f"La conclusión «{statement}» no se sostiene: {main_estimate}. Hay que reformularla.")

    sensitivity = []
    for (p, change, value), c, more in zip(stress, counts[1:], extras[1:]):
        e = estimate(c[main])
        delta = round(e["sharePct"] - main_estimate["sharePct"], 1)
        test = {"parameter": p["parameter"], "change": change, "value": value, **e, "deltaPp": delta, "holds": holds(e)}
        if hasattr(model, "COMPARISON"):  # el parecido con la estadística oficial también se pone a prueba
            test["compared"] = more["facts"][model.COMPARISON[0]]["value"]
        sensitivity.append(test)

    if "facts" in extras[0]:  # la propia prueba de estrés, para que el guion la pueda contar
        extras[0]["facts"] |= told({
            "stress": ("Cuánto se mueve cada supuesto en la prueba de estrés, arriba y abajo", round(100 * STRESS), "%"),
            "stress_tests": ("Pruebas de estrés", len(sensitivity), "pruebas"),
            "stress_holds": ("Pruebas de estrés en que se sostiene la conclusión", sum(s["holds"] for s in sensitivity), "pruebas"),
        })

    metric = np.round(first.metric, 2)
    featured = []  # de cada resultado, el ensayo más corriente; empieza por el de la conclusión

    def feature(run: Run, trial: int, label: str, **variant) -> None:
        lines = [json.dumps(e, ensure_ascii=False) for e in model.events(run, trial)]
        about = {"facts": told(model.trial_facts(run, trial, first))} if hasattr(model, "trial_facts") else {}
        featured.append({"index": trial, "label": label, **variant, "events": "\n".join(lines) + "\n", "steps": run.steps, **about})

    clear = np.ones(TRIALS, dtype=bool) if first.clear is None else first.clear
    for i in sorted(range(len(model.OUTCOMES)), key=lambda i: i != main):
        members = np.flatnonzero((first.outcome == i) & clear)
        if len(members) == 0:
            continue
        spread = max(float(np.ptp(metric)), 1e-9)
        typical = np.abs(metric[members] - np.median(metric[members])) / spread
        typical += np.abs(first.settled[members] - np.median(first.settled[members])) / first.steps
        feature(first, int(members[np.argmin(typical)]), model.OUTCOMES[i][1])
    for (key, label, _), run in zip(variants, changed):  # la misma mesa y la misma suerte, con otra regla
        feature(run, featured[0]["index"], label, variant=key)
    for trial in chosen:  # no son los más corrientes: el guion tiene que decir que están elegidos
        feature(first, trial, "La mesa elegida")
        for (key, label, _), run in zip(variants, changed):
            feature(run, trial, label, variant=key)
        for c, run in zip(countries, abroad):  # con la misma suerte y la salida de cada país
            feature(run, trial, c["country"], variant=c["country"].lower())

    result = {
        "outcomes": [
            {"key": key, "label": label, "role": role, **estimate(n)}
            for (key, label, role), n in zip(model.OUTCOMES, counts[0])
        ],
        "outcomeByTrial": first.outcome.tolist(),
        "settledStepByTrial": first.settled.tolist(),
        "metric": {
            "label": model.METRIC[0],
            "unit": model.METRIC[1],
            "byTrial": metric.tolist(),
            **{name: float(np.quantile(metric, q)) for name, q in (("p05", 0.05), ("median", 0.5), ("p95", 0.95))},
        },
        "conclusion": {
            "statement": statement,
            "outcome": claimed,
            "rangePct": [low, high],
            "robust": all(s["holds"] for s in sensitivity),
        },
        "sensitivity": sensitivity,
        "featuredTrials": featured,
        **extras[0],
    }
    if hasattr(model, "REFERENCE"):
        result["metric"]["reference"] = {"label": model.REFERENCE[0], "count": extras[0]["facts"][model.REFERENCE[1]]["value"]}
    if countries:
        result["countries"] = [
            {"country": c["country"], "datumId": c["id"], "parameter": model.COUNTRY[0], "value": c["value"], "counts": n, **estimate(n[main]), **more}
            for c, n, more in zip(countries, counts[1 + len(stress) :], extras[1 + len(stress) :])
        ]
        if hasattr(model, "COUNTRY_FACT"):
            result["countryFact"] = model.COUNTRY_FACT
    if hasattr(model, "COMPARISON"):
        result["comparison"] = {"fact": model.COMPARISON[0], "indicator": model.COMPARISON[1]}
    if variants:
        result["variants"] = [
            {"key": key, "label": label, "changes": [{"parameter": k, "value": v} for k, v in changes.items()], "counts": n, **estimate(n[main]), **more}
            for (key, label, changes), n, more in zip(variants, counts[-len(variants) :], extras[-len(variants) :])
        ]
    return result


def fingerprint(result: dict) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main() -> None:
    result = compute(SEED, ASSUMPTIONS, COUNTRIES, CHOSEN)
    print(f"Semilla {SEED}, {TRIALS} ensayos")
    for o in result["outcomes"]:
        low, high = o["ci95Pct"]
        print(f"  {o['label']}: {o['count']} de {TRIALS} (con un 95 % de confianza, entre el {low} y el {high} %)")

    print(f"\nLa conclusión, al mover cada supuesto un {STRESS:.0%} abajo y arriba")
    names = {a["parameter"]: a["label"] for a in ASSUMPTIONS}
    for s in result["sensitivity"]:
        print(f"  {names[s['parameter']]}, {s['value']:g}: {s['count']} de {TRIALS}{'' if s['holds'] else ', y ya no se sostiene'}")
    print("\nCon otra regla")
    for v in result.get("variants", []):
        print(f"  {v['label']}: {v['count']} de {TRIALS}")
    print("\nCon la salida de cada país")
    for c in result.get("countries", []):
        shown = c.get("facts", {}).get(result.get("countryFact"))  # lo que enseña el gráfico del vídeo
        print(f"  {c['country']}: {shown['label']}: {shown['value']}" if shown else f"  {c['country']}: {c['count']} de {TRIALS}")

    print("\nMás medidas")
    for f in result.get("facts", {}).values():
        print(f"  {f['label']}: {f['value']} {f['unit']}")

    digest = fingerprint(result)
    print(f"\nHuella de todos los resultados: {digest}")
    print("Es la del vídeo" if digest == PUBLISHED else "No es la del vídeo: ha cambiado la semilla, un supuesto, el código o una versión")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
