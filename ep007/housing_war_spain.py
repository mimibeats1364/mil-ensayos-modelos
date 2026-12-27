"""La guerra del bloque: cinco amigos, cinco portales gemelos en la misma calle y quince años, contados mes a mes.

Cada amigo gestiona doce pisos y un local con una receta distinta: cápsulas (Jymmy), tres nóminas y doce meses de aval (Rodrigo),
alquiler congelado (Alex), piso turístico pirata (Nacho) y reforma con licencia que suma puertas nuevas (Rubén).

AVISO, que también se dice en el vídeo: el barrio número 0 es el del vídeo. Sus dados, sus fechas y las constantes de GUION están
puestos a mano para contar una historia (los halla calibrate_housing_war.py). El azar de verdad está en los otros 999 barrios, que la
semilla sortea: sueldos, costes de obra, tiempos del juzgado, turismo, recesiones y dados. Los recuentos «de cada mil» salen de ahí, y
dependen de unas conductas que son supuestos nuestros. De fuentes públicas salen las leyes y los órdenes de magnitud, no las conductas.

Todo va en euros constantes de 2027 y sin IVA. Cada mes se cierra el libro al céntimo; si no cuadra, el modelo se para.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202607
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [0]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "3f8a8ee20f9cee12a494f5a7d13729ab8e0b937d099c4cd6a04d54f8ef791416"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "friends", "label": "Amigos, y portales", "value": 5, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "months", "label": "Meses de cada partida", "value": 180, "unit": "meses", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "start", "label": "Ahorros con que empiezan cuatro de los cinco", "value": 60000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "heritage", "label": "Herencia con que empieza Rodrigo", "value": 600000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "company_value", "label": "Lo que vale la sociedad dueña del edificio", "value": 1080000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "entry", "label": "Dinero líquido que pide Don Anselmo", "value": 365000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "occupancy_goal", "label": "Parte de las casas que hay que tener habitadas", "value": 0.85, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "lease", "label": "Lo que paga cada portal al mes a la propiedad", "value": 2600, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "single_wage", "label": "Sueldo neto mediano de una persona joven del barrio", "value": 1520, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "couple_wage", "label": "Sueldo neto mediano de una pareja del barrio", "value": 2650, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "effort", "label": "Parte del sueldo que se puede ir en vivienda", "value": 0.3, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "inflation", "label": "Subida anual de los precios", "value": 0.02, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "works_inflation", "label": "Subida anual de las obras y los materiales", "value": 0.0313, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "tax", "label": "Lo que se lleva Hacienda de las ganancias", "value": 0.2, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "court_months", "label": "Meses que tarda el juzgado en resolver un impago", "value": 26, "unit": "meses", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "capsule", "label": "Precio de una cápsula al mes", "value": 780, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "night", "label": "Precio de una noche en el piso turístico", "value": 140, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "strict_rent", "label": "Alquiler que pide Rodrigo", "value": 1350, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "frozen_rent", "label": "Alquiler congelado de Alex", "value": 450, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "fair_rent", "label": "Alquiler de Rubén", "value": 740, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "market_rent", "label": "Alquiler medio del barrio", "value": 960, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "demand_elasticity", "label": "Cuánto baja el alquiler al sumar puertas", "value": 0.7, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "dead_spaces", "label": "Locales y trasteros muertos del barrio que admiten vivienda", "value": 114, "unit": "locales", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "fumble", "label": "Números del dado que son pifia crítica", "value": 5, "unit": "de 100", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "shocks", "label": "Si hay averías y turistas", "value": 1, "unit": "sí o no", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "two_keys", "label": "Si rige el Pacto de las Dos Llaves", "value": 0, "unit": "sí o no", "integer": True, "bounds": None, "stressed": False},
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

from types import SimpleNamespace



NAMES = ("alex", "jymmy", "ruben", "rodrigo", "nacho")
ALEX, JYMMY, RUBEN, RODRIGO, NACHO = range(5)
MONTHS, YEARS, FLATS, POOL = 180, 15, 12, 1_000

PARAMETERS = (
    "friends", "months", "start", "heritage", "company_value", "entry", "occupancy_goal", "lease", "single_wage", "couple_wage", "effort",
    "inflation", "works_inflation", "tax", "court_months", "capsule", "night", "strict_rent", "frozen_rent", "fair_rent", "market_rent",
    "demand_elasticity", "dead_spaces", "fumble", "shocks", "two_keys",
)
OUTCOMES = (
    ("puertas", "Gana quien suma puertas nuevas", "cooperates"),
    ("otra", "Gana otra de las cuatro recetas", "breaks"),
    ("nadie", "Nadie acaba con el bloque lleno, limpio y más dinero", "observes"),
)
METRIC = ("Patrimonio real de Rubén a los quince años", "€")
CLAIM = ("Sumar viviendas nuevas con licencia y llenarlas es la receta que más veces gana, pero no llega a la mitad de los barrios", "puertas", (30, 50))
COUNTRY = None
VARIANTS = (
    ("clon", "El clon: sin rotura de caldera y sin turistas durante tres años", {"shocks": 0}),
    ("dos_llaves", "El Pacto de las Dos Llaves", {"two_keys": 1}),
)

# Fechas del vídeo, en meses desde enero de 2027
BOTS, LETTER, PELAYO, SEAL, BOILER, FINE, HEAT_PUMP = 40, 43, 54, 79, 97, 101, 128
RECESSION, CLONE_END, TRACK = 109, 132, 120
FUMBLES = {"bots": 97, "tenant": 98, "seal": 96, "vote": 88}
SHOP = {ALEX: 1_340, JYMMY: 2_600, RUBEN: 0, RODRIGO: 3_100, NACHO: 1_900}  # alquiler de cada local; el semisótano de Rubén va en su portal
SHOP_RENT = sum(SHOP.values())
BILLS = {"capsules": 22_000, "grill": 26_000, "locks": 24_000, "demolition": 48_000, "heat_pump": 64_000}  # lo que factura Rubén a sus amigos, sin IVA
NEW_FLATS, CAPSULES, ROOMS = 4, 60, 36
FLAT_COST = 100  # lo que gasta al mes un piso habitado: seguro, desgaste y agua común
BURNT = 18  # quien se va antes de estos meses, se va quemado
VOTE_OK = 35  # el dado de la asamblea: hasta aquí, la derrama se aprueba
ROOM_BLACK, ROOMS_BLACK = 850, 3

# El barrio del vídeo: constantes calibradas a mano para la historia (ver el aviso). Las halla calibrate_housing_war.py
GUION: dict[str, float] = {
    "singles": 0.6, "turn": 0.6847, "burn_pool": 0.8874, "season": 2.7717,
    "jymmy_life": 2_516.1215, "jymmy_feud": 2_503.6454, "jymmy_cafe": 3_013.1511, "nacho_life": 6_843.8502,
    "nacho_poor": 3_887.9357, "rodrigo_life": 3_301.4071, "alex_keep": 2_807.7913, "alex_thrift": 0.278,
    "ruben_life": 4_908.6762, "ruben_keep": 4_462.9015,
}
SOLVENT = 7  # cuántos vecinos solventes hacen falta para que uno firme con doce meses de aval; con el sueldo mediano, siete pisos llenos

LUCK = ("wage", "works", "tourism", "court", "coliving", "clients", "strict", "boiler", "slump", "patience", "delay")
DICE = ("bots", "tenant", "seal", "vote")


def draws(p: dict) -> int:
    return 2 * len(LUCK) + len(DICE) * YEARS + 1


def normals(u: np.ndarray) -> np.ndarray:
    """Dos números del sorteo dan uno de la campana (Box y Muller)."""
    return np.sqrt(-2 * np.log(1 - u[:, 0::2])) * np.cos(2 * np.pi * u[:, 1::2])


def luck(p: dict, u: np.ndarray, scripted: bool) -> SimpleNamespace:
    """La suerte de cada barrio. La fila 0 se cambia por la del vídeo: todo en el centro, y los dados y las fechas a mano."""
    n, cut = len(u), 2 * len(LUCK)
    z = dict(zip(LUCK, normals(u[:, :cut]).T))
    dice = np.floor(100 * u[:, cut : cut + len(DICE) * YEARS]).astype(int).reshape(n, len(DICE), YEARS) + 1
    slump = 61 + np.floor(100 * u[:, -1]).astype(int)  # la recesión empieza entre el año seis y el catorce
    if scripted:
        for k in z:
            z[k][0] = 0
        dice[0] = 50
        for k, (name, year) in enumerate(zip(DICE, (4, 5, 7, 9))):
            dice[0, k, year - 1] = FUMBLES[name]
        slump[0] = RECESSION
    return SimpleNamespace(
        wage=np.exp(0.12 * z["wage"]), works=np.exp(0.15 * z["works"]), tourism=np.exp(0.15 * z["tourism"]),
        court=np.clip(np.rint(p["court_months"] * np.exp(0.4 * z["court"])), 4, 60), coliving=np.exp(0.08 * z["coliving"]),
        clients=np.exp(0.35 * z["clients"]), strict=np.exp(0.25 * z["strict"]), boiler=np.rint(BOILER * np.exp(0.3 * z["boiler"])),
        slump=np.exp(0.4 * z["slump"]), slump_at=slump, patience=np.exp(0.3 * z["patience"]), delay=np.rint(6 * np.exp(0.5 * z["delay"])),
        dice=dict(zip(DICE, dice.transpose(1, 0, 2))),
    )


def quantiles(n: int) -> np.ndarray:
    """Los n cuantiles centrales de la campana, sin depender de scipy: se invierte la curva acumulada."""
    x = np.linspace(-5, 5, 20_001)
    cdf = np.cumsum(np.exp(-x * x / 2))
    return np.interp((np.arange(n) + 0.5) / n, cdf / cdf[-1], x)


def neighbours(p: dict, singles: float) -> np.ndarray:
    """Los mil hogares que buscan casa, por lo que ganan al mes: gente sola y parejas, cada grupo alrededor de su mediana."""
    alone = round(POOL * singles)
    return np.concatenate([p["single_wage"] * np.exp(0.33 * quantiles(alone)), p["couple_wage"] * np.exp(0.36 * quantiles(POOL - alone))])


def cents(x: np.ndarray) -> np.ndarray:
    return np.round(x, 2)


def play(p: dict, u: np.ndarray, g: dict, scripted: bool = True) -> SimpleNamespace:
    n, keys, clone = len(u), bool(p["two_keys"]), not p["shocks"]
    s = luck(p, u, scripted)
    video = np.zeros(n, bool)
    video[0] = scripted
    zero = lambda: np.zeros(n)  # noqa: E731
    flag = lambda: np.zeros(n, bool)  # noqa: E731

    # ---- quién puede pagar qué ----
    wages = neighbours(p, g["singles"])[None, :] * s.wage[:, None]
    reach = lambda rent: rent / p["effort"]  # noqa: E731  lo que hay que ganar para que ese alquiler no pase del esfuerzo sano
    stuck = ((wages >= reach(p["frozen_rent"])) & (wages < reach(p["fair_rent"]))).sum(1)  # solo les cabe la casa congelada: la cola de Alex
    crammed = np.where((wages >= p["capsule"] / 0.75) & (wages < p["capsule"] / 0.48), wages, np.nan)  # quién acaba en una cápsula
    with np.errstate(all="ignore"):
        bite = np.nan_to_num(p["capsule"] / np.nanmedian(crammed, 1), nan=0.6)  # qué parte del sueldo se le va
    bite_mid = 0.58  # la parte del sueldo que se va en la cápsula en el barrio central
    solvent = (wages >= 3 * p["strict_rent"]).sum(1) * s.strict  # quién gana tres veces el alquiler de Rodrigo…
    stable_ok = (wages >= reach(p["fair_rent"])).mean(1)

    cash = np.zeros((n, 5))
    cash[:] = p["start"]
    cash[:, RODRIGO] = p["heritage"]
    company = np.zeros((n, 5))  # el valor neto de la sociedad matriz, en quien la compre
    owner, sold = np.full(n, -1), np.full(n, 0)
    level, works = 1.0, 1.0
    capsules, sealed, squat, fined = np.full(n, CAPSULES), flag(), zero(), flag()
    damp, black_from, black_to = zero(), np.full((n, 3), 999.0), np.full((n, 3), 999.0)
    pressure, broken, repaired, alert = zero(), flag(), flag(), zero()
    letter, cleanup = np.full(n, 999.0), np.full(n, 999.0)
    waiting, opened = zero(), zero()
    exits, burnt = np.zeros((n, 5)), zero()
    lived = np.zeros((n, 5))  # suma de ocupación, para la media
    billed, black, forgone = zero(), zero(), zero()
    did = {k: flag() for k in ("inspected", "squatted", "sealed", "damp", "black", "cafe")}
    cafe_last = zero()
    h = {k: np.zeros((n, MONTHS, 5)) for k in ("income", "cost", "tax", "flow", "net", "occupancy")}
    h |= {k: np.zeros((n, MONTHS)) for k in ("waiting", "exits", "rent", "dark", "capsules", "damp", "black", "billed", "doors")}
    before, worst, seen = cash.copy(), 0.0, {}

    for t in range(MONTHS):
        m, y = t + 1, t // 12
        level *= (1 + p["inflation"]) ** (1 / 12)
        works *= ((1 + p["works_inflation"]) / (1 + p["inflation"])) ** (1 / 12)  # lo que suben los oficios por encima de lo demás
        cloned = clone and BOILER <= m <= CLONE_END
        tourists = 0.0 if cloned or keys else 1.0
        slump = np.where((m >= s.slump_at), np.minimum(1, (m - s.slump_at + 1) / 6), 0) * s.slump
        income, cost, taxable = np.zeros((n, 5)), np.zeros((n, 5)), np.zeros((n, 5))
        profit_tax = np.full((n, 5), p["tax"])
        gain, owed = np.zeros((n, 5)), np.zeros((n, 5))  # lo que cambia sin pasar por caja, y las facturas entre amigos
        rolls = {k: d[:, y] >= 100 - p["fumble"] + 1 for k, d in s.dice.items()}
        yearly = lambda at: np.where(video, m == at, t % 12 == 5)  # noqa: E731  en el vídeo, en su mes; en los demás barrios, cada junio

        # el alquiler matriz de los pisos y el del local, igual para los cinco
        cost += p["lease"] + np.array([SHOP[k] for k in range(5)])

        # 1. Jymmy: cinco cápsulas por piso, y el café de abajo
        if keys:
            rent_j = min(p["effort"] * p["couple_wage"], 750)
            occ = np.full(n, 0.97)
            income[:, JYMMY] += FLATS * rent_j * occ
            cost[:, JYMMY] += FLATS * FLAT_COST + g["jymmy_life"] * 0.45
            profit_tax[:, JYMMY] = 0
            leaving = np.full(n, FLATS * 0.12 / 12)
        else:
            if m == 1:
                owed[:, JYMMY] += BILLS["capsules"]
                cost[:, JYMMY] += 40_000  # el café y los muebles
            turn = np.clip(g["turn"] * bite / bite_mid, 0.2, 0.95)
            occ = np.clip(0.88 * s.coliving - 0.05 * np.minimum(slump, 1.5), 0.3, 0.97)
            quit_ = 1 - (1 - turn) ** (1 / 12)
            leaving = capsules * occ * quit_
            income[:, JYMMY] += capsules * occ * p["capsule"]
            cost[:, JYMMY] += capsules * 230 + 0.25 * capsules * occ * p["capsule"] + leaving * 700 + g["jymmy_life"]
            burnt += leaving * (1 - (1 - quit_) ** min(BURNT, m))
            strike = ~sealed & rolls["seal"] & yearly(SEAL)
            if strike.any():
                owed[:, JYMMY] += np.where(strike, BILLS["demolition"], 0)
                cost[:, JYMMY] += np.where(strike, 30_000, 0)  # la multa grave
                exits[:, JYMMY] += np.where(strike, (CAPSULES - ROOMS) * occ, 0)
                capsules = np.where(strike, ROOMS, capsules)
                sealed |= strike
                did["sealed"] |= strike
            feud = (alert > 0) & (m <= 66)
            cost[:, JYMMY] += np.where(feud, g["jymmy_feud"], 0)
        # quien se deja medio sueldo en la cama corta primero el café
        cafe = 1_500 - g["jymmy_cafe"] * np.clip((bite - 0.3) / (bite_mid - 0.3), 0, 1.6) * slump if not keys else np.full(n, 1_500.0)
        income[:, JYMMY] += np.maximum(cafe, 0)
        cost[:, JYMMY] += np.maximum(-cafe, 0)
        if m > MONTHS - 60:
            cafe_last += cafe
        exits[:, JYMMY] += leaving
        h["occupancy"][:, t, JYMMY] = occ * capsules / CAPSULES if not keys else occ

        # 2. Rodrigo: tres nóminas, doce meses de aval y un asador
        if m == 1:
            cost[:, RODRIGO] += 120_000 - BILLS["grill"]
            owed[:, RODRIGO] += BILLS["grill"]
        if keys:
            full = np.full(n, float(FLATS))
            rent_r = p["effort"] * p["couple_wage"]
            profit_tax[:, RODRIGO] = 0
        else:
            fear = np.clip(s.court / 26, 0.4, 1.5)  # cuanto más tarda el juzgado, más filtro pone
            full = np.clip(np.floor(solvent / (SOLVENT * fear) + 0.5) + (1 if cloned else 0), 0, FLATS)  # y sin maletas de madrugada, uno más
            rent_r = p["strict_rent"]
        dark = FLATS - full
        income[:, RODRIGO] += full * rent_r
        cost[:, RODRIGO] += full * FLAT_COST + dark * 60 + g["rodrigo_life"]
        grill = -2_100 if not keys else -600  # entre semana, un asador de 65 € en esta calle no se llena
        cost[:, RODRIGO] += -grill - SHOP[RODRIGO]  # la pérdida ya lleva dentro el alquiler del local
        forgone += dark * (rent_r - FLAT_COST)
        exits[:, RODRIGO] += full * 0.10 / 12

        # 3. Alex: el alquiler congelado, la librería a coste y la caldera
        open_flats = FLATS - damp
        fee = p["frozen_rent"] / level if not keys else 590.0
        income[:, ALEX] += open_flats * fee
        income[:, ALEX] += SHOP[ALEX]  # la librería vende a coste: paga su alquiler y nada más
        thrift = np.where(damp > 0, g["alex_thrift"], 1)  # sin caja, la cooperativa solo arregla lo urgente…
        cost[:, ALEX] += g["alex_keep"] * works * s.works * open_flats / FLATS * thrift
        income[:, ALEX] += p["lease"] * damp / FLATS  # …y el piso que no se puede habitar deja de pagar alquiler matriz
        profit_tax[:, ALEX] = 0
        if not keys:
            cold = ~broken & (m >= s.boiler) & (not clone or m > CLONE_END) & (m < 169)
            if cold.any():
                broken |= cold
                seen.setdefault("coop_cash", float(cash[0, ALEX])) if cold[0] else None
                passes = cold & (s.dice["vote"][:, min(y, YEARS - 1)] <= VOTE_OK)
                cost[:, ALEX] += np.where(passes, 38_000, 0)
                income[:, ALEX] += np.where(passes, 38_000, 0)  # la derrama la ponen los vecinos
                repaired |= passes
                fails = cold & ~passes
                damp = np.where(fails, 4, damp)
                exits[:, ALEX] += np.where(fails, 4, 0)
                did["damp"] |= fails
                pressure += np.where(fails, 10, 0)
            grant = broken & ~repaired & (m >= s.boiler + HEAT_PUMP - BOILER)  # la ayuda pública para la aerotermia
            if grant.any():
                repaired |= grant
                owed[:, ALEX] += np.where(grant, BILLS["heat_pump"], 0)
                income[:, ALEX] += np.where(grant, BILLS["heat_pump"], 0)
            # cuanto más vale en negro lo que se paga a 450, antes se subarrienda
            pressure += (ROOM_BLACK * ROOMS_BLACK - fee) / 2_100 / 125 * (0.75 if cloned else 1) * (m > 12)
            for k in range(3):
                starts = (black_from[:, k] == 999) & (pressure >= (1 + 0.02 * k) * s.patience)
                black_from[:, k] = np.where(starts, m + 1, black_from[:, k])
                black_to[:, k] = np.where(starts, m + 1 + np.rint(18.67 * s.court / 26), black_to[:, k])
        letting = ((black_from <= m) & (m < black_to)).sum(1)
        did["black"] |= letting > 0
        black += letting * (ROOM_BLACK * ROOMS_BLACK - p["frozen_rent"])
        waiting = stuck * np.minimum(1, m / 57)
        h["occupancy"][:, t, ALEX] = (open_flats - letting) / FLATS

        # 4. Nacho: doce pisos de papel, doce cajetines en la farola
        if keys or cloned:
            stay = np.full(n, 0.96)
            rent_n = p["effort"] * p["couple_wage"] if keys else p["market_rent"]
            income[:, NACHO] += FLATS * stay * rent_n
            cost[:, NACHO] += FLATS * FLAT_COST + g["nacho_life"] * (0.45 if keys else 1)
            profit_tax[:, NACHO] = 0 if keys else p["tax"]
            exits[:, NACHO] += FLATS * 0.12 / 12
            home_n = stay
        else:
            if m == 1:
                cost[:, NACHO] += 18_000  # cajetines, muebles y taquillas
            attack = (letter == 999) & rolls["bots"] & yearly(BOTS)
            cost[:, NACHO] += np.where(attack, 2_400, 0)
            letter = np.where(attack, m + 3, letter)
            did["inspected"] |= attack
            alert = np.where(letter <= m, 1.0, 0.0)
            enters = (squat == 0) & (cleanup == 999) & rolls["tenant"] & yearly(PELAYO)
            squat = np.where(enters, s.court, squat)
            cleanup = np.where(enters, m + s.court, cleanup)
            did["squatted"] |= enters
            lost = (squat > 0).astype(float)
            squat = np.maximum(squat - 1, 0)
            owed[:, NACHO] += np.where(cleanup == m, BILLS["locks"], 0)
            pays = ~fined & (letter < 999) & (m >= letter + FINE - LETTER)
            cost[:, NACHO] += np.where(pays, 45_000, 0)
            fined |= pays
            nights = 30.4 * np.clip(0.57 * s.tourism, 0.1, 0.9) * (1 - 0.17 * np.minimum(slump, 1.5)) * np.where(alert > 0, 0.85, 1)
            tour = (FLATS - lost) * nights * p["night"]
            season = (FLATS - lost) * 0.8 * p["market_rent"]  # tras la multa, alquiler de temporada
            take = np.where(fined, season, tour)
            income[:, NACHO] += take
            cost[:, NACHO] += np.where(fined, 0.1 * take, 0.43 * take) + 1_400 + lost * 260 + np.where(fined, g["nacho_poor"], g["nacho_life"])  # limpieza, plataforma, ropa; y el aire de Don Pelayo
            exits[:, NACHO] += np.where(fined, (FLATS - lost) * g["season"] / 12, 0)
            if m == 1:
                exits[:, [JYMMY, NACHO]] += FLATS  # los vecinos de siempre, a la calle
            home_n = np.where(fined, 0.8, 0.0)
        h["occupancy"][:, t, NACHO] = home_n
        h["occupancy"][:, t, RODRIGO] = full / FLATS

        # 5. Rubén: ferretería, reformas y cuatro casas donde no las había
        if m == 1:
            cost[:, RUBEN] += 46_000 * s.works  # la obra de las dos entreplantas, a precio de coste
        ready = m > (s.delay if not keys else 2)
        homes = FLATS + np.where(ready, NEW_FLATS, 0)
        occ = np.clip(0.985 * np.minimum(1, stable_ok / 0.25), 0.4, 0.985)
        income[:, RUBEN] += homes * occ * p["fair_rent"]
        cost[:, RUBEN] += homes * (FLAT_COST + 280 / 12) + g["ruben_life"] + 0.15 * p["lease"]
        profit_tax[:, RUBEN] = 0 if keys else p["tax"]
        income[:, RUBEN] += 1_100 * s.clients * (1 - 0.09 * np.minimum(slump, 1.5))  # el mostrador
        exits[:, RUBEN] += homes * 0.06 / 12
        h["occupancy"][:, t, RUBEN] = occ
        jobs = owed.sum(1)
        billed += jobs
        cost += owed
        income[:, RUBEN] += jobs
        cost[:, RUBEN] += 0.5 * jobs * s.works / np.maximum(s.clients, 0.5) ** 0.2  # materiales y cuadrilla

        # 6. El dueño de la sociedad cobra los locales de los demás
        rows = np.flatnonzero(owner >= 0)
        if len(rows):
            who = owner[rows]
            shops = SHOP_RENT - np.array([SHOP[k] for k in range(5)])[who]
            income[rows, who] += shops
            cost[rows, who] += g["ruben_keep"]  # el fondo de obra de la finca, para que no reviente ninguna caldera más

        # 7. Se cierra el libro, al céntimo
        taxable = np.maximum(income - cost, 0)
        income, cost, tax = cents(income), cents(cost), cents(taxable * profit_tax)
        flow = cents(income - cost - tax)
        assert np.array_equal(np.rint(100 * income) - np.rint(100 * cost) - np.rint(100 * tax), np.rint(100 * flow)), f"no cuadra el mes {m}"
        melt = np.maximum(cash, 0) * (1 - (1 + p["inflation"]) ** (-1 / 12))  # el dinero quieto pierde lo que suben los precios
        cash = cash + flow - melt

        # 8. El Buzón Matriz: caja, casas llenas y ni una sanción
        lived += h["occupancy"][:, t]
        if m >= TRACK:
            clean = np.ones((n, 5), bool)
            clean[:, JYMMY] = ~sealed
            clean[:, NACHO] = ~fined & (letter == 999) & keys
            able = (cash >= p["entry"]) & (lived / m > p["occupancy_goal"]) & clean & (owner < 0)[:, None]
            wins = able.any(1)
            first = np.argmax(np.where(able, cash, -1), 1)
            for w in np.flatnonzero(wins):
                j = first[w]
                cash[w, j] -= p["entry"]
                company[w, j] = p["company_value"]
                gain[w, j] = p["company_value"] - p["entry"]
                owner[w], sold[w] = j, m

        # 9. El barrio: puertas, cola y alquiler medio
        if keys:
            opened = np.minimum(1, m / 60) * p["dead_spaces"]
            doors = (FLATS - 7) + FLATS + 7 + opened  # las de Rodrigo, las de Nacho, las de Alex que ni se cierran ni se subarriendan, y las nuevas
            served = doors * (1 + 0.12 * max(0, m - 30) / 12)
            waiting = np.maximum(waiting - served, 0)
            stock = POOL - stuck
            rent = p["market_rent"] * ((stock + doors) / stock) ** (-1 / p["demand_elasticity"])
            h["doors"][:, t] = doors
        else:
            rent = np.full(n, float(p["market_rent"]))
        if cloned:
            waiting = waiting - FLATS

        net = cash + company
        gap = np.abs(net - before - flow + melt - gain)
        worst = max(worst, float(gap.max()))
        assert worst < 0.05, f"el patrimonio del mes {m} no sale del libro: {worst}"
        before = net
        for key, now in (("income", income), ("cost", cost), ("tax", tax), ("flow", flow), ("net", net)):
            h[key][:, t] = now
        for key, now in (("waiting", waiting), ("exits", exits.sum(1)), ("rent", rent), ("dark", dark), ("capsules", capsules), ("damp", damp), ("black", letting), ("billed", billed)):
            h[key][:, t] = now

    did["cafe"] = cafe_last < 0
    distinct = lambda moves, people: people * (1 - np.exp(-moves / people))  # noqa: E731  mudanzas -> personas: hay quien se muda dos veces
    burnt = distinct(burnt, POOL * g["burn_pool"])
    h["exits"] = distinct(h["exits"], POOL)
    return SimpleNamespace(
        p=p, h=h, did=did, luck=s, final=h["net"][:, -1], worst=worst, owner=owner, sold=sold, exits=exits, burnt=burnt, stuck=stuck, bite=bite, turn=np.clip(g["turn"] * bite / bite_mid, 0.2, 0.95),
        lived=lived / MONTHS, billed=billed, black=black, forgone=forgone, black_from=black_from, black_to=black_to, **seen,
    )


def winners(w: SimpleNamespace) -> np.ndarray:
    """Quién gana en cada barrio y en cada mes, o -1 si nadie: patrimonio neto y estabilidad.

    Gana el que más patrimonio tiene de entre quienes conservan más de lo que pusieron, con el bloque habitado por encima de lo que pide
    Don Anselmo y sin sanción. El piso turístico sin licencia y las cápsulas precintadas no cuentan como bloque limpio.
    """
    p, net = w.p, w.h["net"]
    start = np.array([p["heritage"] if k == RODRIGO else p["start"] for k in range(5)])
    lived = np.cumsum(w.h["occupancy"], 1) / np.arange(1, MONTHS + 1)[None, :, None]
    clean = np.ones(net.shape, bool)
    clean[:, :, JYMMY] = w.h["capsules"] == CAPSULES
    clean[:, :, NACHO] = bool(p["two_keys"])
    fit = (lived > p["occupancy_goal"]) & clean & (net > start)
    return np.where(fit.any(2), np.argmax(np.where(fit, net, -np.inf), 2), -1)


def run(p: dict, u: np.ndarray) -> Run:
    if p["friends"] != len(NAMES) or p["months"] != MONTHS:
        raise SystemExit(f"Este tablero es de {len(NAMES)} amigos y {MONTHS} meses")
    w = play(p, u, GUION)
    w.first = winners(w)
    outcome = np.select([w.first == RUBEN, w.first >= 0], [0, 1], 2)
    return Run(outcome=outcome[:, -1], metric=w.final[:, RUBEN], settled=settled_step(outcome), steps=MONTHS, log=w)


def hundreds(x: float) -> int:
    """En pantalla los patrimonios van redondeados a cien euros, con su signo."""
    return int(np.sign(x) * 100 * np.floor(abs(float(x)) / 100 + 0.5))


def facts(run: Run, base: Run) -> dict:
    w = run.log
    n = lambda mask: int(np.sum(mask))  # noqa: E731
    slow = w.luck.court > 24
    shut = 100 * w.h["dark"].mean(1) / FLATS
    legal = 100 * (w.h["damp"][:, -36:].max(1) + (w.black_from < 999).sum(1)) / FLATS
    out = {
        "friends": ("Amigos", len(NAMES), "amigos"),
        "months": ("Meses de cada barrio", MONTHS, "meses"),
        "years": ("Años de cada barrio", YEARS, "años"),
        "worlds": ("Barrios simulados", len(w.final), "barrios"),
        "flats": ("Pisos de cada portal", FLATS, "pisos"),
        "neighbours": ("Vecinos que buscan techo en cada barrio", POOL, "vecinos"),
        "cap_supply_loss": ("Pisos del portal congelado que dejan de estar en alquiler legal, de media", round(float(legal.mean())), "%"),
        "speculative_collapse": ("Barrios en que el café de abajo acaba en pérdidas y se van quemados más de 300 inquilinos", n(w.did["cafe"] & (w.burnt > 300)), "barrios"),
        "legal_fear_empty": ("Pisos de Rodrigo vacíos, de media, en los barrios en que el juzgado tarda más de dos años", round(float(shut[slow].mean())), "%"),
        "slow_courts": ("Barrios en que el juzgado tarda más de dos años", n(slow), "barrios"),
        "ruben_wins": ("Barrios en que gana Rubén: más patrimonio, bloque lleno y sin sanciones", n(w.first[:, -1] == RUBEN), "barrios"),
        "nobody_wins": ("Barrios en que nadie cumple las tres cosas", n(w.first[:, -1] < 0), "barrios"),
        "ruben_owner": ("Barrios en que Rubén compra la sociedad", n(w.owner == RUBEN), "barrios"),
        "rodrigo_wins": ("Barrios en que gana Rodrigo", n(w.first[:, -1] == RODRIGO), "barrios"),
        "jymmy_wins": ("Barrios en que gana Jymmy", n(w.first[:, -1] == JYMMY), "barrios"),
        "nacho_wins": ("Barrios en que gana Nacho", n(w.first[:, -1] == NACHO), "barrios"),
        "alex_wins": ("Barrios en que gana Alex", n(w.first[:, -1] == ALEX), "barrios"),
        "jymmy_sealed": ("Barrios en que precintan las cápsulas", n(w.did["sealed"]), "barrios"),
        "black_market": ("Barrios en que aparece el subarriendo en negro", n(w.did["black"]), "barrios"),
        "all_positive": ("Barrios en que los cinco acaban con saldo positivo", n((w.final > 0).all(1)), "barrios"),
    }
    for i, name in enumerate(NAMES):
        out[f"{name}_richest"] = (f"Barrios en que {name.capitalize()} acaba con más dinero que nadie, sin mirar nada más", n(np.argmax(w.final, 1) == i), "barrios")
        out[f"{name}_grows"] = (f"Barrios en que {name.capitalize()} acaba con más de lo que puso", n(w.final[:, i] > (w.p["heritage"] if i == RODRIGO else w.p["start"])), "barrios")
        out[f"{name}_median"] = (f"Patrimonio final de {name.capitalize()} en el barrio del medio", hundreds(np.median(w.final[:, i])), "€")
    return out


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    """Los hitos de un barrio, en euros de hoy redondeados a cien."""
    w, t, p = run.log, trial, run.log.p
    net, h = w.h["net"][t], w.h
    at = lambda who, month: hundreds(net[month - 1, who])  # noqa: E731
    ends = {name: at(i, MONTHS) for i, name in enumerate(NAMES)}
    out = {f"{name}_end": (f"Patrimonio de {name.capitalize()} a los quince años", ends[name], "€") for name in NAMES}
    out |= {
        "seed": ("Semilla publicada", 202607, "semilla"),
        "waiting": ("Jóvenes en la lista de espera de Alex", int(round(h["waiting"][t, -1])), "jóvenes"),
        "rent_end": ("Alquiler medio del barrio al final", int(round(h["rent"][t, -1], -1)), "€/mes"),
        "rodrigo_dark": ("Pisos cerrados de Rodrigo al final", int(h["dark"][t, -1]), "pisos"),
        "exits": ("Vecinos distintos que han tenido que hacer cajas y dejar su bloque", int(round(h["exits"][t, -1])), "vecinos"),
    }
    if p["two_keys"]:
        old = base.log.h
        out |= {
            "rent_cut": ("Lo que baja el alquiler medio", round(100 * (1 - h["rent"][t, -1] / old["rent"][t, -1])), "%"),
            "waiting_cut": ("Lo que baja la lista de espera", round(100 * (1 - h["waiting"][t, -1] / old["waiting"][t, -1])), "%"),
            "doors": ("Puertas que entran en alquiler", int(round(h["doors"][t, -1])), "puertas"),
        }
        return out
    if not p["shocks"]:
        end = CLONE_END
        return out | {
            "clone_dark": ("Pisos cerrados de Rodrigo en el clon", int(h["dark"][t, end - 1]), "pisos"),
            "clone_burned": ("Lo que ha quemado Rodrigo de la herencia al acabar el clon", int(1000 * round((p["heritage"] - net[end - 1, RODRIGO]) / 1000)), "€"),
            "clone_waiting": ("Jóvenes que siguen fuera en el clon", int(round(h["waiting"][t, end - 1])), "jóvenes"),
            "clone_black_year": ("Año en que brota el subarriendo en el clon", int((w.black_from[t].min() - 1) // 12 + 1), "año"),
        }
    lost = p["heritage"] - ends["rodrigo"]
    out |= {
        "start": ("Lo que ponen cuatro de los cinco", p["start"], "€"),
        "heritage": ("La herencia de Rodrigo", p["heritage"], "€"),
        "ratio": ("Cuántas veces más tiene Rodrigo al salir", round(p["heritage"] / p["start"]), "a uno"),
        "nacho_3": ("Nacho al acabar el año tres", at(NACHO, 36), "€"),
        "jymmy_3": ("Jymmy al acabar el año tres", at(JYMMY, 36), "€"),
        "jymmy_5": ("Jymmy al acabar el año cinco", at(JYMMY, 60), "€"),
        "ruben_3": ("Rubén al acabar el año tres", at(RUBEN, 36), "€"),
        "alex_3": ("Alex al acabar el año tres", at(ALEX, 36), "€"),
        "rodrigo_9": ("Rodrigo al empezar el año nueve", at(RODRIGO, 96), "€"),
        "nacho_debt": ("Lo que debe Nacho a los quince años", -ends["nacho"], "€"),
        "rodrigo_floor": ("Lo que se da por perdido de la herencia en la apuesta", 150_000 if lost > 150_000 else 0, "€"),
        "rodrigo_lost": ("Lo que pierde Rodrigo de la herencia", lost, "€"),
        "alex_lost": ("Lo que pierde Alex de lo que puso", p["start"] - ends["alex"], "€"),
        "capsules": ("Cápsulas de Jymmy", CAPSULES, "cápsulas"),
        "per_flat": ("Cápsulas por piso", CAPSULES // FLATS, "cápsulas"),
        **{key: (label, p[key], unit) for key, label, unit in (
            ("capsule", "La cama en una cápsula", "€/mes"), ("night", "Una noche en el piso turístico", "€"), ("strict_rent", "El alquiler de Rodrigo", "€/mes"),
            ("frozen_rent", "El alquiler congelado de Alex", "€/mes"), ("fair_rent", "El alquiler de Rubén", "€/mes"), ("market_rent", "El alquiler medio del barrio", "€/mes"),
            ("single_wage", "Sueldo neto mediano de quien busca casa a solas", "€/mes"),
        )},
        "occupancy_goal": ("Lo que pide Don Anselmo de casas habitadas", round(100 * p["occupancy_goal"]), "%"),
        "bots_bill": ("Lo que paga Nacho por las reseñas falsas", 2_400, "€"),
        "nacho_fine": ("La multa por los pisos turísticos", 45_000, "€"),
        "grill_cost": ("Lo que invierte Rodrigo en el asador", 120_000, "€"),
        "die_faces": ("Caras del dado", 100, "caras"),
        "flat_take": ("Lo que saca Jymmy por piso", CAPSULES // FLATS * p["capsule"], "€/mes"),
        "sealed": ("Cápsulas precintadas", CAPSULES - ROOMS, "cápsulas"),
        "turnover": ("Inquilinos de Jymmy que se van cada año", round(100 * float(w.turn[t])), "%"),
        "bite": ("Parte del sueldo que se va en la cápsula", round(100 * float(w.bite[t])), "%"),
        "burnt": ("Inquilinos que dejan a Jymmy en menos de año y medio", int(round(w.burnt[t], -1)), "inquilinos"),
        "dark_pct": ("Pisos de Rodrigo cerrados", round(100 * float(h["dark"][t].mean()) / FLATS), "%"),
        "forgone_year": ("Lo que Rodrigo deja de ingresar al año, neto de gastos", int(round(w.forgone[t] / YEARS)), "€/año"),
        "grill_loss": ("Lo que pierde el asador al mes", 2_100, "€/mes"),
        "occupancy": ("Casas de Rubén ocupadas, de media", round(100 * float(w.lived[t, RUBEN]), 1), "%"),
        "homes": ("Casas de Rubén", FLATS + NEW_FLATS, "casas"),
        "new_homes": ("Casas nuevas de Rubén", NEW_FLATS, "casas"),
        "fair_effort": ("Parte del sueldo de una pareja que cuesta la casa de Rubén", round(100 * p["fair_rent"] / p["couple_wage"]), "%"),
        "billed": ("Lo que factura Rubén a sus cuatro amigos", int(round(w.billed[t])), "€"),
        "capsules_bill": ("La obra de las cápsulas", BILLS["capsules"], "€"),
        "demolition_bill": ("La demolición", BILLS["demolition"], "€"),
        "shop_rent": ("Lo que cobra al mes el dueño por los cuatro locales", SHOP_RENT, "€/mes"),
        "grill_rent": ("Lo que paga Rodrigo por el local del asador", SHOP[RODRIGO], "€/mes"),
        "company_value": ("Lo que vale la sociedad, neta de deudas", p["company_value"], "€"),
        "entry": ("Lo que pide Don Anselmo", p["entry"], "€"),
        "sold_month": ("Mes en que Rubén compra la sociedad", int(w.sold[t]), "mes"),
        "rent_months": ("Meses que llevan pagándole", MONTHS - int(w.sold[t]), "meses"),
        "court": ("Meses que aguanta Don Pelayo", int(w.luck.court[t]), "meses"),
        "coop_cash": ("Lo que queda en la cuenta de la cooperativa cuando revienta la caldera", hundreds(w.coop_cash) if t == 0 else 0, "€"),
        "boiler_bill": ("La factura de la caldera", 38_000, "€"),
        "boiler_door": ("Lo que tocaría a cada puerta", 38_000 // FLATS, "€"),
        "black_total": ("Lo que mueve el subarriendo en negro", int(1000 * round(w.black[t] / 1000)), "€"),
        "black_room": ("Lo que piden por habitación, en negro", ROOM_BLACK, "€/mes"),
        "black_gain": ("Lo que saca al mes quien subarrienda", ROOM_BLACK * ROOMS_BLACK - p["frozen_rent"], "€/mes"),
        "damp": ("Pisos de Alex cerrados por humedades", int(h["damp"][t, -1]), "pisos"),
        "works_rise": ("Lo que suben los oficios en ocho años", round(100 * ((1 + p["works_inflation"]) ** 8 - 1)), "%"),
        **{f"die_{k}": (f"Dado: {k}", int(FUMBLES[k]) if t == 0 else 0, "de 100") for k in DICE},
        "fumble_from": ("Desde qué número es pifia crítica", 100 - p["fumble"] + 1, "de 100"),
    }
    return out


def events(run: Run, trial: int) -> list[dict]:
    """La historia para la pantalla: una línea con la calle, otra con los mil barrios y una por mes."""
    w, t, h = run.log, trial, run.log.h
    bits = lambda mask: "".join("1" if x else "0" for x in mask)  # noqa: E731
    first = w.first[:, -1]
    lines = [
        {"kind": "calle", "names": list(NAMES), "months": MONTHS, "start": [w.p["heritage"] if k == RODRIGO else w.p["start"] for k in range(5)], "entry": w.p["entry"], "keys": int(w.p["two_keys"]), "dice": [FUMBLES[k] for k in DICE]},
        {"kind": "mil", "ruben": bits(first == RUBEN), "cafe": bits(w.did["cafe"] & (w.burnt > 300)), "negro": bits(w.did["black"]), "juzgado": bits(w.luck.court > 24)},
    ]
    for k in range(MONTHS):
        lines.append({
            "kind": "mes", "m": k + 1, "net": [round(float(v)) for v in h["net"][t, k]], "cola": round(float(h["waiting"][t, k])), "huyen": round(float(h["exits"][t, k])),
            "rent": round(float(h["rent"][t, k])), "vacios": int(h["dark"][t, k]), "caps": int(h["capsules"][t, k]), "humedad": int(h["damp"][t, k]), "negro": int(h["black"][t, k]), "obra": round(float(h["billed"][t, k])),
        })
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
