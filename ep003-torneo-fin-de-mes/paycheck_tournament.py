"""Torneo de fin de mes: seis personas con el mismo sueldo durante sesenta nóminas.

Las seis cobran lo mismo, pagan los mismos gastos fijos y, en cada vida, sufren la misma bolsa, la misma inflación y las mismas facturas en
los mismos meses. Solo cambia qué hacen el día 2 con lo que les queda:

- Paco lo deja en la cuenta, al 0 %.
- Sofía se gasta una parte fija en caprichos pequeños. Lo que sobra, a la cuenta.
- Borja lo compromete casi todo en plazos: cuando acaba de pagar una cosa, la cambia por otra. Vive al día: los euros del principio y lo que le
  sobra se le van en rondas, y las facturas, a la tarjeta, que devuelve con esos restos.
- Mateo lo mete todo en un fondo global, sin guardar nada. Una factura va a la tarjeta con la cuota mínima mientras quepa; la que no cabe se
  paga vendiendo. Si vende en plena caída se marea: deja de comprar hasta que la bolsa recupera su máximo.
- Valeria espera en una cuenta remunerada. Entra con todo cuando la bolsa cueste un 25 % menos que el día en que empezó a esperar.
- Lucas llena primero un escudo de tres meses de gastos en la misma cuenta. Después, una transferencia automática al mismo fondo que Mateo no
  se para nunca: si el escudo está tocado, la mitad lo rellena y la otra mitad sigue entrando.

En cada vida hay un Año Tormenta. Es una regla del tablero, no un pronóstico: el cuarto año trae uno de los siete peores trimestres de la
bolsa mundial desde 1990, y los doce meses que vinieron detrás, tal como fueron. En el tercer mes de la caída llega la factura gorda. El
resto de los meses, la bolsa sube y baja con la media y la volatilidad de esa misma serie. La inflación de cada año es la de un año de verdad.

Se cuenta lo que cada cual tiene menos lo que debe. Las cosas compradas no cuentan, los plazos pendientes sí.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202603
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [302]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "0d9445413a1b805c623be085df04256b5185084806f4531de6660bc39c5692e6"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "salary", "label": "Sueldo neto al mes", "value": 1600, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "basics", "label": "Gastos fijos, parte del sueldo", "value": 75, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "start", "label": "Lo que hay en la cuenta el primer día", "value": 600, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "inflation", "label": "Inflación media anual", "value": 2.1, "unit": "%", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "market", "label": "Lo que sube la bolsa mundial al año, de media", "value": 8.46, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "fee", "label": "Comisión del fondo al año", "value": 0.2, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "volatility", "label": "Volatilidad de la bolsa al año", "value": 13.3, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "savings_rate", "label": "Cuenta remunerada", "value": 2.0, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "card_rate", "label": "Interés de la tarjeta a plazos", "value": 18.27, "unit": "%", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "card_limit", "label": "Límite de la tarjeta de Mateo", "value": 1600, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "instalment_rate", "label": "TAE de las compras a plazos", "value": 7.54, "unit": "%", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "bumps", "label": "Meses con un bache de 120 a 250 €", "value": 12, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "breakdowns", "label": "Meses con una avería de 550 a 900 €", "value": 6, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "storm", "label": "Hay Año Tormenta", "value": 1, "unit": "sí", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "storm_bill", "label": "La factura gorda del Año Tormenta", "value": 3000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "shield", "label": "El escudo de Lucas, en meses de gastos básicos", "value": 3, "unit": "meses", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "ants", "label": "Lo que se le va a Sofía al mes en cosas pequeñas", "value": 270, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "plans", "label": "Lo que Borja lleva a plazos al mes", "value": 350, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "discount", "label": "La rebaja que espera Valeria", "value": 25, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": False},
    {"parameter": "dizzy", "label": "Mateo se marea si vende en plena caída", "value": 1, "unit": "sí", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "rescue", "label": "Dos reglas pequeñas para Sofía y Borja", "value": 0, "unit": "no", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "from_peak", "label": "Valeria mide su rebaja desde el máximo", "value": 0, "unit": "no", "integer": True, "bounds": [0, 1], "stressed": False},
]
COUNTRIES = [
    {"id": "S4.d1", "country": "ES", "value": 2.1},  # Banco Mundial, 2026
    {"id": "S4.d2", "country": "MX", "value": 4.4},  # Banco Mundial, 2026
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

PARAMETERS = (
    "salary", "basics", "start", "inflation", "market", "fee", "volatility", "savings_rate", "card_rate", "card_limit", "instalment_rate",
    "bumps", "breakdowns", "storm", "storm_bill", "shield", "ants", "plans", "discount", "dizzy", "rescue", "from_peak",
)
OUTCOMES = (
    ("lucas_ahead", "Lucas acaba por delante de Mateo", "cooperates"),
    ("mateo_ahead", "Mateo acaba por delante de Lucas", "breaks"),
)
METRIC = ("Ventaja de Lucas sobre Mateo al acabar, en euros del primer día", "€")
CLAIM = ("Lucas acaba por delante de Mateo en más de la mitad de las vidas", "lucas_ahead", (50, 100))
COUNTRY = ("inflation", "cpi_mean")
COUNTRY_FACT = "paco_lost"
VARIANTS = (
    ("rescue", "Dos reglas pequeñas para Sofía y Borja", {"rescue": 1}),
    ("calm", "Sin Año Tormenta", {"storm": 0}),
    ("steady", "Mateo no se marea", {"dizzy": 0}),
    ("peak", "Valeria cuenta su 25 % desde el máximo", {"from_peak": 1}),
)

MONTHS = 60
PLAYERS = PACO, SOFIA, BORJA, MATEO, VALERIA, LUCAS = range(6)
NAMES = ("paco", "sofia", "borja", "mateo", "valeria", "lucas")
# Inflación de cada año en España, de diciembre a diciembre, 2006-2025 (INE)
PRICES = np.array([2.7, 4.2, 1.4, 0.8, 3.0, 2.4, 2.9, 0.3, -1.0, 0.0, 1.6, 1.1, 1.2, 0.8, -0.5, 6.5, 5.7, 3.1, 2.8, 2.9])
# Los siete trimestres en que las bolsas de los países desarrollados cayeron un 15 % o más desde julio de 1990, y los doce meses siguientes. En %, mes a mes
# (Kenneth R. French Data Library, Developed 3 Factors: Mkt-RF más RF)
STORMS = {
    "1990-07": [1.45, -10.11, -11.29, 10.03, -3.15, 1.71, 3.01, 9.51, -1.85, 1.07, 1.2, -5.65, 3.96, -0.83, 3.31],
    "2001-07": [-2.3, -4.13, -9.73, 2.8, 5.7, 0.81, -2.93, -0.59, 4.79, -2.33, 0.49, -5.32, -8.57, 0.33, -10.2],
    "2002-07": [-8.57, 0.33, -10.2, 6.08, 5.26, -4.12, -2.63, -1.75, -0.25, 8.8, 6.67, 2.16, 2.28, 2.8, 1.4],
    "2008-09": [-12.13, -19.43, -6.5, 4.44, -8.55, -9.92, 7.29, 11.42, 9.95, -0.25, 8.61, 3.89, 4.47, -2.1, 3.64],
    "2011-07": [-1.7, -7.51, -9.2, 10.01, -2.64, -0.44, 5.61, 4.93, 1.24, -1.11, -8.87, 4.85, 0.85, 2.79, 3.08],
    "2020-01": [-1.07, -8.42, -13.65, 10.68, 5.31, 2.77, 4.35, 6.85, -2.98, -2.59, 13.35, 4.83, -0.54, 2.88, 3.12],
    "2022-04": [-8.17, 0.31, -8.63, 7.87, -4.03, -9.27, 7.02, 7.54, -4.0, 7.27, -2.33, 2.63, 1.57, -1.25, 6.0],
}
STORM_STARTS = (37, 48)  # el primer mes de la caída, contando desde 1: la tormenta empieza en el cuarto año
FALL = 3  # meses que dura la caída; en el último llega la factura gorda
BUMP, BREAKDOWN = (120, 250), (550, 900)  # euros de un bache y de una avería
SPREAD = 0.2  # la factura gorda, un 20 % arriba o abajo
MINIMUM = 50  # cuota mínima de la tarjeta, en euros al mes
DIP = 0.10  # vender en plena caída es hacerlo con la bolsa al menos un 10 % por debajo de su máximo
SMALL_SHIELD = 1000  # el mini-escudo de Sofía y de Borja cuando cambian de reglas
# Lo que Borja lleva a plazos a la vez: precio, número de plazos y mes del primero. Hasta entonces, esa cuota se le va en rondas
PLANS = (("sofá", 900, 36, 8), ("tele", 900, 18, 11), ("móvil", 1100, 36, 13), ("vacaciones", 1560, 12, 13), ("patinete", 450, 12, 5), ("chaqueta", 180, 3, 2))


def draws(p: dict) -> int:
    return 5 * MONTHS + 5 + 4


def monthly(rate: float) -> float:
    """Lo que un tipo anual efectivo suma cada mes."""
    return (1 + rate / 100) ** (1 / 12) - 1


def quota(price: float, months: int, rate: float) -> float:
    """Lo que se paga al mes por algo a plazos, con su TAE."""
    i = monthly(rate)
    return price * i / (1 - (1 + i) ** -months)


def plans_at(month: int, rate: float) -> tuple[list[tuple[str, int, int]], float]:
    """Qué cosas lleva Borja a plazos en un mes y por qué plazo va cada una, y lo que le queda por pagar de todas."""
    i, active, left = monthly(rate), [], 0.0
    for name, price, months, first in PLANS:
        if month >= first:
            paid = (month - first) % months + 1  # al acabar una, empieza otra igual
            active.append((name, paid, months))
            left += quota(price, months, rate) * (1 - (1 + i) ** -(months - paid)) / i
    return active, left


def world(p: dict, u: np.ndarray) -> dict:
    """Lo que les pasa a los seis a la vez: la bolsa, los precios y las facturas de cada mes, en cada vida."""
    trials, row = len(u), np.arange(len(u))
    luck, more = u[:, : 5 * MONTHS].reshape(trials, 5, MONTHS), u[:, 5 * MONTHS :]
    normal = np.sqrt(-2 * np.log(1 - luck[:, 0])) * np.cos(2 * np.pi * luck[:, 1])  # Box-Muller
    move = np.log1p(p["market"] / 100) / 12 + normal * p["volatility"] / 100 / np.sqrt(12)

    bill = np.where(luck[:, 2] < p["bumps"] / 100, BUMP[0] + (BUMP[1] - BUMP[0]) * luck[:, 4], 0.0)
    kind = np.where(bill > 0, 1, 0)
    broken = luck[:, 3] < p["breakdowns"] / 100
    bill[broken], kind[broken] = (BREAKDOWN[0] + (BREAKDOWN[1] - BREAKDOWN[0]) * luck[:, 4])[broken], 2

    first = STORM_STARTS[0] - 1 + (more[:, 0] * (STORM_STARTS[1] - STORM_STARTS[0] + 1)).astype(int)
    which = (more[:, 1] * len(STORMS)).astype(int)
    if p["storm"]:
        real = np.log1p(np.array(list(STORMS.values())) / 100)
        for k in range(real.shape[1]):
            inside = first + k < MONTHS
            move[row[inside], first[inside] + k] = real[which[inside], k]
        month = first + FALL - 1
        bill[row, month] += p["storm_bill"] * (1 - SPREAD + 2 * SPREAD * more[:, 2])
        kind[row, month] = 3
    move += np.log1p(-p["fee"] / 100) / 12
    index = np.concatenate([np.ones((trials, 1)), np.exp(np.cumsum(move, axis=1))], axis=1)

    years = PRICES[(more[:, 3 : 3 + MONTHS // 12] * len(PRICES)).astype(int)] - PRICES.mean() + p["inflation"]
    prices = np.concatenate([np.ones((trials, 1)), np.cumprod(np.repeat(1 + years / 100, 12, axis=1) ** (1 / 12), axis=1)], axis=1)
    return {"index": index, "peak": np.maximum.accumulate(index, axis=1), "prices": prices, "bill": np.round(bill, 2), "kind": kind, "first": first, "which": which}


def play(p: dict, u: np.ndarray) -> dict:
    """Los sesenta meses de los seis. Cada mes: la nómina, los movimientos del día 2, lo que hace la bolsa y, al final, la factura."""
    w = world(p, u)
    trials, index, bill = len(u), w["index"], w["bill"]
    margin = p["salary"] * (1 - p["basics"] / 100)
    keep, owe = 1 + monthly(p["savings_rate"]), 1 + monthly(p["card_rate"])
    target = p["shield"] * p["salary"] * p["basics"] / 100
    log = {k: np.zeros((trials, MONTHS + 1)) for k in ("shield", "invested", "sold", "mateo_card", "mateo_waiting", "mateo_units", "sofia_card", "borja_card", "borja_pending", "valeria_cash")}
    flag = {k: np.zeros((trials, MONTHS + 1), dtype=bool) for k in ("auto", "dizzy", "valeria_in")}
    net = np.full((trials, MONTHS + 1, len(PLAYERS)), float(p["start"]))

    def account(save: float) -> dict:
        """Quien solo guarda. Si no le llega, la tarjeta; y antes de guardar nada, la devuelve."""
        return {"save": save, "cash": np.full(trials, float(p["start"])), "card": np.zeros(trials), "units": np.zeros(trials)}

    def deposit(a: dict) -> None:
        back = np.minimum(a["card"], a["save"])
        a["card"] = a["card"] - back
        a["cash"] = a["cash"] + a["save"] - back

    def charge(a: dict, b: np.ndarray, price: np.ndarray | None = None) -> None:
        """Paga una factura: con lo que hay en la cuenta, después vendiendo si se puede, y lo que falte, con la tarjeta."""
        short = np.maximum(b - a["cash"], 0)
        a["cash"] = np.maximum(a["cash"] - b, 0)
        if price is not None:
            sell = np.minimum(short, a["units"] * price)
            a["units"], short = a["units"] - sell / price, short - sell
        a["card"] = a["card"] + short

    def cushion(a: dict, full: float, price: np.ndarray, auto: np.ndarray) -> np.ndarray:
        """El escudo primero. Una vez lleno, la transferencia automática ya no se para: si está tocado, media lo rellena."""
        back = np.minimum(a["card"], a["save"])
        a["card"] = a["card"] - back
        free = a["save"] - back
        fill = np.minimum(np.maximum(full - a["cash"], 0), np.where(auto, free / 2, free))
        a["cash"], a["units"] = a["cash"] + fill, a["units"] + (free - fill) / price
        return auto | (a["cash"] >= full - 1e-9)

    paco, valeria, lucas = account(margin), account(margin), account(margin)
    spend = 0.5 if p["rescue"] else 1.0
    sofia, borja = account(margin - spend * p["ants"]), account(margin - spend * p["plans"])
    small = {id(a): np.zeros(trials, dtype=bool) for a in (sofia, borja)}
    if not p["rescue"]:
        borja["cash"] = np.zeros(trials)  # la primera ronda la paga él
    # Mateo no guarda nada: lo que tiene el primer día también va al fondo
    units, card, waiting = np.full(trials, float(p["start"])), np.zeros(trials), np.zeros(trials)
    dizzy, auto, bought = (np.zeros(trials, dtype=bool) for _ in range(3))
    scale = spend * p["plans"] / sum(quota(price, months, p["instalment_rate"]) for _, price, months, _ in PLANS)
    log["mateo_units"][:, 0] = units

    for t in range(MONTHS):
        now, then, b = index[:, t], index[:, t + 1], bill[:, t]
        # día 2
        deposit(paco)
        auto = cushion(lucas, target, now, auto)
        if p["rescue"]:
            for a in (sofia, borja):
                small[id(a)] = cushion(a, SMALL_SHIELD, now, small[id(a)])
        else:
            deposit(sofia)
            borja["card"] = np.maximum(borja["card"] - borja["save"], 0)  # y lo que no hace falta para la tarjeta, en más rondas
        deposit(valeria)
        cheap = (w["peak"][:, t] if p["from_peak"] else 1) * (1 - p["discount"] / 100)
        bought = bought | (now <= cheap)
        valeria["units"] = valeria["units"] + np.where(bought, valeria["cash"] / now, 0)
        valeria["cash"] = np.where(bought, 0, valeria["cash"])
        least = np.minimum(card, MINIMUM)
        card = card - least
        well = dizzy & (now >= w["peak"][:, t] - 1e-12)  # la bolsa ha vuelto a su máximo: entra con todo lo que había parado
        dizzy = dizzy & ~well
        units = units + np.where(dizzy, 0, (margin - least + waiting) / now)
        waiting = np.where(dizzy, waiting + margin - least, 0)

        # el mes: intereses de las cuentas y de las tarjetas
        for a in (valeria, lucas):
            a["cash"] = a["cash"] * keep
        if p["rescue"]:
            for a in (sofia, borja):
                a["cash"] = a["cash"] * keep
        for a in (paco, sofia, borja, valeria, lucas):
            a["card"] = a["card"] * owe
        card = card * owe

        # y la factura
        charge(paco, b)
        charge(valeria, b, then)
        charge(lucas, b, then)
        for a in (sofia, borja):
            charge(a, b, then)
        fits = card + b <= p["card_limit"]
        due = np.where(fits, 0, card + b)
        card = np.where(fits, card + b, 0)
        used = np.minimum(waiting, due)
        waiting, due = waiting - used, due - used
        sold = np.minimum(due, units * then)
        units, card = units - sold / then, card + due - sold
        if p["dizzy"]:
            dizzy = dizzy | ((sold > 0) & (then <= w["peak"][:, t + 1] * (1 - DIP)))

        pending = scale * plans_at(t + 1, p["instalment_rate"])[1]
        if p["rescue"]:
            pending = np.where(small[id(borja)], pending, 0)  # sin el mini-escudo no se financia nada
        worth = lambda a: a["cash"] + a["units"] * then - a["card"]  # noqa: B023, E731
        net[:, t + 1] = np.stack([worth(paco), worth(sofia), worth(borja) - pending, units * then + waiting - card, worth(valeria), worth(lucas)], axis=1)
        for key, value in (("shield", lucas["cash"]), ("invested", lucas["units"] * then), ("sold", sold), ("mateo_card", card), ("mateo_waiting", waiting), ("mateo_units", units),
                           ("sofia_card", sofia["card"]), ("borja_card", borja["card"]), ("borja_pending", pending), ("valeria_cash", valeria["cash"])):
            log[key][:, t + 1] = value
        for key, value in (("auto", auto), ("dizzy", dizzy), ("valeria_in", bought)):
            flag[key][:, t + 1] = value
    return {**w, **log, **flag, "net": net, "real": net / w["prices"][:, :, None], "p": p}


def run(p: dict, u: np.ndarray) -> Run:
    log = play(p, u)
    lead = log["real"][:, :, LUCAS] - log["real"][:, :, MATEO]
    outcome = np.where(lead > 0, 0, 1)
    return Run(outcome[:, -1], lead[:, -1], settled_step(outcome), MONTHS, log)


def places(run: Run) -> np.ndarray:
    """Con qué acaba cada cual en cada vida, en euros del primer día. Una vida es corriente si lo es para los seis."""
    return run.log["real"][:, -1]


def percentiles(values: np.ndarray) -> np.ndarray:
    """El puesto de cada vida entre las mil, de 0 a 100, para cada columna. Las que empatan comparten el de en medio."""
    ordered = np.sort(values, axis=0)
    side = lambda how: np.stack([np.searchsorted(ordered[:, k], values[:, k], how) for k in range(values.shape[1])], axis=1)  # noqa: E731
    return 50 * (side("left") + side("right")) / len(values)


def _whole(value: float) -> int:
    return int(round(float(value)))


def _number(value: float, digits: int = 1) -> float | int:
    value = round(float(value), digits)
    return int(value) if value == int(value) else value


def facts(run: Run, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo que el guion puede contar de mil vidas. Los euros, del primer día salvo que diga lo contrario."""
    log, p = run.log, run.log["p"]
    real, nominal = log["real"][:, -1], log["net"][:, -1]
    rank = np.argsort(np.argsort(-real, axis=1, kind="stable"), axis=1, kind="stable")
    middle = lambda x: _whole(np.median(x))  # noqa: E731
    title = {"paco": "Paco", "sofia": "Sofía", "borja": "Borja", "mateo": "Mateo", "valeria": "Valeria", "lucas": "Lucas"}
    margin = p["salary"] * (1 - p["basics"] / 100)
    told = {
        "salary": ("Sueldo neto al mes", _number(p["salary"]), "€"),
        "fixed": ("Gastos fijos al mes, iguales para los seis", _number(p["salary"] - margin), "€"),
        "margin": ("Margen libre al mes", _number(margin), "€"),
        "players": ("Personas que cobran lo mismo", len(PLAYERS), "personas"),
        "months": ("Nóminas de cada vida", MONTHS, "nóminas"),
        "years": ("Años de cada vida", MONTHS // 12, "años"),
        "paychecks": ("Nóminas simuladas en total", MONTHS * len(real), "nóminas"),
        "shield_size": ("Lo que cabe en el escudo de Lucas", _number(p["shield"] * (p["salary"] - margin)), "€"),
        "small_shield": ("El mini-escudo de Sofía y de Borja", SMALL_SHIELD, "€"),
    }
    for k, name in enumerate(NAMES):
        told[f"{name}_real"] = (f"Con cuánto acaba {title[name]}, de mediana", middle(real[:, k]), "€")
        told[f"{name}_first"] = (f"Vidas en que {title[name]} acaba en primer lugar", _whole((rank[:, k] == 0).sum()), "vidas")
        told[f"{name}_podium"] = (f"Vidas en que {title[name]} acaba entre los tres primeros", _whole((rank[:, k] <= 2).sum()), "vidas")
        told[f"{name}_rank"] = (f"Puesto medio de {title[name]}", _number(rank[:, k].mean() + 1, 2), "de 6")
        if k != LUCAS:
            told[f"lucas_beats_{name}"] = (f"Vidas en que Lucas acaba por delante de {title[name]}", _whole((real[:, LUCAS] > real[:, k]).sum()), "vidas")
    ants = 0.5 * p["ants"] if p["rescue"] else p["ants"]
    lost = middle(nominal[:, PACO]) - middle(real[:, PACO])
    told |= {
        "paco_nominal": ("Lo que Paco ve en su cuenta el último mes, de mediana, sin descontar la inflación", middle(nominal[:, PACO]), "€"),
        "paco_lost": ("Lo que la inflación le quita de poder de compra", lost, "€"),
        "ants_month": ("Lo que se va cada mes en caprichos pequeños", _number(ants), "€"),
        "ants_36": ("Y en treinta y seis meses", _number(36 * ants), "€"),
        "sofia_saves": ("Lo que Sofía guarda cada mes", _number(margin - ants), "€"),
        "phone_quota": ("Lo que paga Borja al mes por el móvil", _number(quota(PLANS[2][1], PLANS[2][2], p["instalment_rate"])), "€"),
        "sofa_quota": ("Lo que paga Borja al mes por el sofá", _number(quota(PLANS[0][1], PLANS[0][2], p["instalment_rate"])), "€"),
        "storm_from": ("Primer mes en que puede empezar la caída", STORM_STARTS[0], "mes"),
        "borja_red": ("Vidas en que Borja acaba debiendo más de lo que tiene", _whole((real[:, BORJA] < 0).sum()), "vidas"),
        "borja_worse": ("Vidas en que Borja acaba en rojo o peor que el primer día", _whole((real[:, BORJA] < p["start"]).sum()), "vidas"),
        "sofia_red": ("Vidas en que Sofía acaba debiendo más de lo que tiene", _whole((real[:, SOFIA] < 0).sum()), "vidas"),
        "valeria_never": ("Vidas en que Valeria no llega a comprar nunca", _whole((~log["valeria_in"][:, -1]).sum()), "vidas"),
        "mateo_sells": ("Vidas en que Mateo tiene que vender en plena caída", _whole((log["dizzy"].any(axis=1)).sum()) if p["dizzy"] else 0, "vidas"),
        "lucas_sells": ("Vidas en que Lucas acaba con el escudo vacío", _whole((log["shield"][:, 12:] < 1).any(axis=1).sum()), "vidas"),
    }
    if p["rescue"]:
        before = np.median(base.log["real"][:, -1, SOFIA])
        told["sofia_times"] = ("Por cuánto se multiplica lo que tiene Sofía", _number(np.median(real[:, SOFIA]) / before), "veces")
    if not p["storm"]:
        told["mateo_beats_lucas"] = ("Vidas en que Mateo acaba por delante de Lucas", _whole((real[:, MATEO] > real[:, LUCAS]).sum()), "vidas")
    return told


def _average_cost(log: dict, trial: int, month: int) -> float:
    """A qué precio medio ha comprado Mateo lo que tiene al llegar la factura gorda. Hasta entonces, lo normal es que no haya vendido nada."""
    units, index = log["mateo_units"][trial, : month], log["index"][trial]
    bought = np.diff(units, prepend=0.0)
    price = np.concatenate([[index[0]], index[: month - 1]])  # las del mes t se compran el día 2, al precio con que empieza
    grown = np.maximum(bought, 0)
    return float((grown * price).sum() / grown.sum())


def trial_facts(run: Run, trial: int, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo mismo, de una sola vida. `percentile` es el puesto entre las mil de quien más lejos queda del medio: con él y con `tail`, el vídeo no puede hacer pasar por corriente una vida rara."""
    log, values = run.log, places(run)
    seats = percentiles(values)[trial]
    far = int(np.argmax(np.abs(seats - 50)))
    mine = values[trial, far]
    tail = min((values[:, far] <= mine).sum(), (values[:, far] >= mine).sum())
    gap = np.abs(values[:, far] - places(base)[:, far])
    first, index, peak = int(log["first"][trial]), log["index"][trial], log["peak"][trial]
    down = lambda month: _whole(100 * (1 - index[month] / peak[month]))  # noqa: E731
    broken = [int(t) for t in np.flatnonzero(log["kind"][trial] == 2)]
    full = np.flatnonzero(log["auto"][trial])
    nominal, real = log["net"][trial, -1], values[trial]
    shown = {
        "percentile": ("Puesto entre las mil vidas de quien más se aparta del medio", _number(seats[far]), "%"),
        "place_low": ("El puesto más bajo de los seis en su propia fila de mil", _number(seats.min()), "%"),
        "place_high": ("Y el más alto", _number(seats.max()), "%"),
        "tail": ("Vidas que acaban como esta o todavía más lejos de la mediana", _whole(tail), "vidas"),
        "paco_nominal": ("Lo que Paco ve en su cuenta el último mes", _whole(nominal[PACO]), "€"),
        "paco_real": ("Lo que compra, en euros del primer día", _whole(real[PACO]), "€"),
        "paco_lost": ("Lo que se ha llevado la inflación", _whole(nominal[PACO]) - _whole(real[PACO]), "€"),
        "shield_month": ("Mes en que Lucas completa su escudo", int(full[0]) if len(full) else MONTHS, "mes"),
        "lead_18": ("Lo que Mateo le saca a Lucas en el mes 18", _whole(log["net"][trial, 18, MATEO] - log["net"][trial, 18, LUCAS]), "€"),
    }
    if run is not base:
        shown["apart"] = ("Vidas que se separan de la suya de siempre tanto o más que esta", _whole((gap >= gap[trial] - 1e-9).sum()), "vidas")
    if run.log["p"]["storm"]:
        month = first + FALL
        shown |= {
            "storm_month": ("Mes en que empieza la caída", first + 1, "mes"),
            "storm_bill_month": ("Mes de la factura gorda", month, "mes"),
            "storm_bill": ("La factura gorda", _whole(log["bill"][trial, month - 1]), "€"),
            **{f"fall_{k}": (f"Lo que ha caído la bolsa desde su máximo, a los {k} meses", down(first + k), "%") for k in range(1, FALL + 1)},
            "fall_most": ("Lo más que llega a caer desde su máximo", _whole(100 * (1 - (index / peak).min())), "%"),
            "above_start": ("Cuánto más cuesta la bolsa en el fondo que el primer día", _whole(100 * (index[month] - 1)), "%"),
            "from_target": ("Los puntos que le faltan a Valeria para su precio", _whole(100 * index[month]) - _whole(100 - run.log["p"]["discount"]), "puntos"),
            "sold": ("Lo que Mateo vende para pagarla", _whole(log["sold"][trial, month]), "€"),
            "below_cost": ("Cuánto más barato vende de lo que le costó, de media", _number(100 * (1 - index[month] / _average_cost(log, trial, month))), "%"),
        }
    for n, t in enumerate(broken[:4], start=1):
        shown[f"breakdown_{n}_month"] = (f"Mes de la avería {n}", t + 1, "mes")
        shown[f"breakdown_{n}"] = (f"La avería {n}", _whole(log["bill"][trial, t]), "€")
        for name, paid, _ in plans_at(t + 1, run.log["p"]["instalment_rate"])[0]:
            if name in ("sofá", "móvil"):
                shown[f"{'sofa' if name == 'sofá' else 'phone'}_{n}"] = (f"Por qué plazo va Borja con el {name} en la avería {n}", paid, "plazo")
    return shown


def events(run: Run, trial: int) -> list[dict]:
    """Una línea para el tablero y otra por mes, con lo que tiene cada cual, en euros de ese mes y del primer día."""
    log, p = run.log, run.log["p"]
    cents = lambda x: [round(float(v), 2) for v in x]  # noqa: E731
    lines = [{"kind": "paychecks", "months": MONTHS, "salary": p["salary"], "fixed": p["salary"] * p["basics"] / 100, "start": p["start"], "shield": p["shield"] * p["salary"] * p["basics"] / 100,
              "ants": p["ants"], "storm": [int(log["first"][trial]) + 1, int(log["first"][trial]) + FALL] if p["storm"] else None, "players": list(NAMES)}]
    for t in range(MONTHS + 1):
        one = lambda key: round(float(log[key][trial, t]), 2)  # noqa: B023, E731
        lines.append({
            "kind": "month", "month": t, "index": round(float(log["index"][trial, t]), 4), "prices": round(float(log["prices"][trial, t]), 5),
            "bill": round(float(log["bill"][trial, t - 1]), 2) if t else 0, "why": [None, "bump", "breakdown", "storm"][int(log["kind"][trial, t - 1])] if t else None,
            "net": cents(log["net"][trial, t]), "real": cents(log["real"][trial, t]),
            "shield": one("shield"), "auto": bool(log["auto"][trial, t]), "sold": one("sold"), "card": one("mateo_card"), "waiting": one("mateo_waiting"), "dizzy": bool(log["dizzy"][trial, t]),
            "sofia_card": one("sofia_card"), "borja_card": one("borja_card"), "pending": one("borja_pending"), "valeria_in": bool(log["valeria_in"][trial, t]),
            "plans": [list(x) for x in plans_at(t, p["instalment_rate"])[0]] if t else [],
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
