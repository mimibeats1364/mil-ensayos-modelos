"""Cinco amigos, veinticinco años: el mismo primer sueldo, cinco maneras de hacerse rico y trescientos meses de cuentas.

Todo va en euros constantes: lo que compran hoy. El dinero parado pierde cada mes la inflación, y las deudas también.

Cada mes, para cada amigo, el libro se cierra al céntimo:
    ingresos - gastos de vida - impuestos - cuotas de deuda = flujo de caja
y, aparte, el patrimonio (activos menos deudas) solo puede moverse por ese flujo, por lo que se amortiza, por lo que cambian de precio
las cosas y por los traspasos con nombre (una estafa, un préstamo entre amigos, una venta forzada). Las dos cuentas se comprueban en los
trescientos meses de los mil mundos.

 Jymmy    invierte el 22 % de su primer sueldo y una parte fija de cada subida, todos los meses, en un fondo indexado. No vende por miedo.
 Alex     guarda todo en el banco hasta que le estafan; con oficio propio, aparta seis meses de gastos e indexa el resto.
 Nacho    apuesta lo que tiene hasta que se queda sin nada. Si un club le bloquea el dinero, mete a Alex para salir.
 Rodrigo  compra tres pisos con toda la hipoteca que le dan y sin reserva.
 Rubén    guarda liquidez, monta una asesoría y compra lo que otros malvenden. También a sus amigos.

EL MUNDO 0 ES EL DEL VÍDEO, Y NO SALE DEL AZAR. Su bolsa, su inflación, su Euríbor, sus dos dados (84 y 79) y las constantes de GUION
están puestos a mano para contar una historia concreta. Los otros 999 mundos sortean todo eso con la semilla, y a cada amigo le toca la
misma estrategia. Lo que se puede decir de «cada mil mundos» sale de ahí, no de la historia.

Los tramos del IRPF y del ahorro son los del BOE; el Euríbor medio, el del BCE, y la rentabilidad de la bolsa, la del anuario de Dimson,
Marsh y Staunton. Las probabilidades de estafa, impago y pleito son supuestos nuestros, y por eso se mueven un 20 % en la prueba de estrés.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202606
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [0]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "89e8314276906bdfe4a773329e9ee2955463b70fa27b7573b495afdf5cd59f54"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "friends", "label": "Amigos", "value": 5, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "months", "label": "Meses de cada mundo", "value": 300, "unit": "meses", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "first_wage", "label": "Primer sueldo neto al mes, igual para los cinco", "value": 1400, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "goal", "label": "La corona: patrimonio real a los cuarenta y cinco años", "value": 500000, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "invest_share", "label": "Parte del primer sueldo que invierte Jymmy", "value": 0.22, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "raise_share", "label": "Parte de cada subida de sueldo que invierte Jymmy", "value": 0.75, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "equity_return", "label": "Rentabilidad real de la bolsa mundial, por año", "value": 0.052, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "equity_vol", "label": "Cuánto se mueve la bolsa en un año", "value": 0.17, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "inflation", "label": "Inflación media por año", "value": 0.027, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "euribor", "label": "Euríbor medio", "value": 0.0194, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "spread", "label": "Diferencial de las hipotecas", "value": 0.01, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "house_return", "label": "Subida real de la vivienda, por año", "value": 0.012, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "deposit", "label": "Entrada que pone Rodrigo en cada piso", "value": 0.1, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "purchase_tax", "label": "Impuestos y gastos de comprar un piso", "value": 0.1, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "jobless", "label": "Probabilidad de perder el trabajo cada año", "value": 0.06, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "club_survives", "label": "Probabilidad de que el club aguante seis meses desde que bloquea los retiros", "value": 0.18, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "tenant_ok", "label": "Probabilidad de que un piso sin reserva pase la crisis sin impagos", "value": 0.24, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "rescue", "label": "Lo que Jymmy presta a Rodrigo en la crisis", "value": 18000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "flat_discount", "label": "Descuento con que Rubén se queda el piso de un amigo", "value": 0.35, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "lawsuit", "label": "Probabilidad de que un juez anule cada jugada de Rubén", "value": 0.35, "unit": "parte", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "firewall", "label": "La Cláusula Cortafuegos firmada (1) o en un cajón (0)", "value": 0, "unit": "sí o no", "integer": True, "bounds": None, "stressed": False},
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



NAMES = ("jymmy", "alex", "nacho", "rodrigo", "ruben")
JYMMY, ALEX, NACHO, RODRIGO, RUBEN = range(5)
YEARS = 25
MONTHS = 12 * YEARS
START_AGE = 20
GOAL = 500_000  # la corona: patrimonio neto real al acabar el mes 300

# Ley 35/2006, arts. 63 y 66 (tipos estatales; se supone la misma escala autonómica) y cotización del trabajador, por año
BRACKETS = np.array([0, 12_450, 20_200, 35_200, 60_000, 300_000], float)
RATES = 2 * np.array([9.5, 12, 15, 18.5, 22.5, 24.5]) / 100
MINIMUM = 5_550  # mínimo personal
DEDUCTIBLE = 2_000  # otros gastos del trabajo
SOCIAL = 0.065
SAVINGS_BRACKETS = np.array([0, 6_000, 50_000, 200_000, 300_000], float)
SAVINGS_RATES = np.array([19, 21, 23, 27, 30]) / 100

PARAMETERS = (
    "friends", "months", "first_wage", "goal", "invest_share", "raise_share", "equity_return", "equity_vol", "inflation", "euribor",
    "spread", "house_return", "deposit", "purchase_tax", "jobless", "club_survives", "tenant_ok", "rescue", "flat_discount", "lawsuit",
    "firewall",
)
OUTCOMES = (
    ("paciente", "Jymmy acaba con más que Rubén", "cooperates"),
    ("cazador", "Rubén acaba con más que Jymmy", "breaks"),
)
METRIC = ("Patrimonio real de Jymmy a los cuarenta y cinco años", "€")
CLAIM = ("En más de la mitad de los mundos, quien caza a sus amigos acaba con menos dinero que quien invierte cada mes", "paciente", (50, 80))
COUNTRY = None
VARIANTS = (("cortafuegos", "La servilleta firmada: la Cláusula Cortafuegos", {"firewall": 1}),)

# Fechas de la historia, en meses desde los veinte años
BOOM, NACHO_LOW, CLUB_IN, INVITE, COLLAPSE = 30, 94, 94, 98, 103
CRISIS, RESCUE, BONUS = 125, 132, 144
OPTION, BAR = 178, 299
FLATS = (45, 70, 116)  # cuándo compra Rodrigo cada piso
TRADE = 156  # desde aquí Alex vive de su oficio

# El mundo del vídeo: constantes calibradas a mano para la historia (ver el aviso de arriba). Las halla calibrate_wealth_betrayal.py
GUION: dict[str, float] = {
    "bull_1": 0.0095, "bull_2": 0.0133873, "bull_3": 0.0048198, "bull_4": 0.0077968, "bull_5": 0.0031729, "crown_month": 0.0250789,
    "euribor_before": 0.0089933, "house_up": 0.0442174, "jymmy_top": 3194.341, "alex_top": 3300, "nacho_top": 1900, "rodrigo_top": 3600,
    "ruben_top": 6500, "alex_night": 380, "alex_save": 458.6524, "alex_slow": 101.8205, "alex_trade": 0.4201642, "alex_cf": 598.7207,
    "nacho_small": 70.09284, "nacho_fade": 0.9760834, "nacho_chase": 250, "nacho_pay": 248.7919, "nacho_cf": 583.9547, "flat_a": 95000,
    "flat_b": 160000, "flat_c": 150000, "extract": 70196.03, "reform": 0.2, "rent": 0.0320513, "levy": 4500, "rodrigo_save": 0.52,
    "rodrigo_show": 0.0268632, "rodrigo_storm": 0.45, "rodrigo_late": 0.2356794, "rodrigo_cf": 0.4320525, "rodrigo_party": 3000,
    "ruben_save": 0.2051409, "ruben_firm": 0.45, "ruben_hunt": 0.0857375, "ruben_clean": 0.041818, "bar_value": 330000,
}

NORMALS = {"equity": MONTHS, "inflation": YEARS, "euribor": YEARS, "house": YEARS, "bets": YEARS, "business": YEARS, "careers": 5}
UNIFORMS = {"club": 1, "tenant": YEARS, "layoff": 5 * YEARS, "refinance": 1, "deals": 4, "suits": 5, "bar": 1, "wear": 1, "divorce": 1}


def draws(p: dict) -> int:
    return 2 * sum(NORMALS.values()) + sum(UNIFORMS.values())


def net_year(gross: np.ndarray) -> np.ndarray:
    """Sueldo neto de un año. Escala doblada: la estatal y otra igual de la comunidad autónoma."""
    base = np.maximum(gross * (1 - SOCIAL) - DEDUCTIBLE, 0)
    return gross * (1 - SOCIAL) - np.maximum(scale(base, BRACKETS, RATES) - scale(np.minimum(base, MINIMUM), BRACKETS, RATES), 0)


def scale(base: np.ndarray, brackets: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Un impuesto por tramos."""
    tops = np.append(brackets[1:], np.inf)
    return sum(rate * np.clip(base - low, 0, top - low) for low, top, rate in zip(brackets, tops, rates))


GROSS_GRID = np.linspace(0, 400_000, 40_001)
NET_GRID = net_year(GROSS_GRID)


def gross_for(net: np.ndarray) -> np.ndarray:
    """El bruto mensual que deja ese neto mensual."""
    return np.interp(12 * net, NET_GRID, GROSS_GRID) / 12


def cents(x: np.ndarray) -> np.ndarray:
    return np.round(x, 2)


def normals(u: np.ndarray) -> np.ndarray:
    """Dos números del sorteo dan uno de la campana (Box y Muller)."""
    a, b = u[:, 0::2], u[:, 1::2]
    return np.sqrt(-2 * np.log(1 - a)) * np.cos(2 * np.pi * b)


def luck(p: dict, u: np.ndarray) -> SimpleNamespace:
    """La suerte de cada mundo. La fila 0 se cambia luego por la del vídeo."""
    n, cut = len(u), 2 * sum(NORMALS.values())
    z, rest, out, at = normals(u[:, :cut]), u[:, cut:], {}, 0
    for key, size in NORMALS.items():
        out[key], at = z[:, at : at + size], at + size
    at = 0
    for key, size in UNIFORMS.items():
        out[key], at = rest[:, at : at + size], at + size

    def drift(shocks: np.ndarray, mean: float, spread: float, memory: float, low: float, high: float) -> np.ndarray:
        """Una serie anual que recuerda la del año anterior."""
        path, now = np.zeros((n, YEARS)), np.zeros(n)
        for y in range(YEARS):
            now = memory * now + spread * np.sqrt(1 - memory**2) * shocks[:, y]
            path[:, y] = np.clip(mean + now, low, high)
        return path

    vol = p["equity_vol"] / np.sqrt(12)
    s = SimpleNamespace(
        equity=np.exp(np.log1p(p["equity_return"]) / 12 + vol * out["equity"]) - 1,
        inflation=drift(out["inflation"], p["inflation"], 0.018, 0.6, -0.01, 0.10),
        euribor=drift(out["euribor"], p["euribor"], 0.018, 0.75, -0.005, 0.0539),  # el mínimo y el máximo de la serie del BCE
        house=drift(out["house"], p["house_return"], 0.06, 0.5, -0.18, 0.18),
        bets=np.exp(-0.75 + 1.25 * out["bets"]),  # de cada euro apostado en un año vuelven, en el centro, 47 céntimos
        # el despacho del vídeo deja 6.500 € limpios al mes: eso es una racha. En el centro deja menos de la mitad, como un buen sueldo
        business=np.exp(0.55 * np.cumsum(out["business"], 1) / np.sqrt(np.arange(1, YEARS + 1)) - 0.8),
        careers=np.exp(0.18 * out["careers"]),
        club=np.floor(100 * out["club"][:, 0]).astype(int) + 1,
        tenant=np.floor(100 * out["tenant"]).astype(int) + 1,
        fired=out["layoff"].reshape(n, 5, YEARS) < p["jobless"],
        refinance=out["refinance"][:, 0] < 0.5,
        deals=out["deals"], suits=out["suits"] < p["lawsuit"], bar=out["bar"][:, 0] < 0.8,
        wear=np.floor(3 * out["wear"][:, 0]).astype(int), divorce=out["divorce"][:, 0] < 0.4,
    )
    s.fired[:, RUBEN] = False  # a partir de los 28 es autónomo: su riesgo va en `business`
    return s


def script(s: SimpleNamespace, g: dict) -> None:
    """La suerte del mundo del vídeo, puesta a mano."""
    m = np.arange(1, MONTHS + 1)
    r = 0.011 * np.sin(2.1 * m) + 0.008 * np.sin(5.3 * m)  # vaivén de adorno: que un año bueno no sea una línea recta
    for (a, b), key in (((1, 36), "bull_1"), ((43, 125), "bull_2"), ((145, 281), "bull_3"), ((283, 288), "bull_4"), ((289, 298), "bull_5")):
        r[a - 1 : b] += g[key]
    for a, b, total in ((37, 42, 0.76), (126, 131, 0.62), (133, 144, 1.36), (299, 300, 0.86)):  # las tres caídas y el rebote
        r[a - 1 : b] = total ** (1 / (b - a + 1)) - 1
    r[131], r[281] = 0, g["crown_month"]
    s.equity[0] = r
    inflation = np.array([2.1, 2.3, 2.6, 2.4, 2.8, 3.0, 3.07, 2.5, 2.4, 3.4, 5.8, 3.9, 2.6, 2.2, 2.0, 2.1, 2.4, 2.5, 2.3, 2.6, 2.7, 2.4, 2.3, 2.5, 2.6]) / 100
    s.inflation[0] = inflation
    s.euribor[0] = np.array([1.0, 1.2, 1.5, 1.6, 1.4, 1.2, 0.9, 0.6, 0.4, 100 * g["euribor_before"], 4.6, 3.8, 3.1, 2.6, 2.3, 2.1, 2.0, 2.0, 2.2, 2.3, 2.1, 2.0, 1.9, 2.0, 2.1]) / 100
    s.house[0] = 0.012
    s.house[0, 6:15] = g["house_up"]
    s.bets[0] = 1
    s.business[0] = s.careers[0] = 1
    s.club[0] = 84
    s.tenant[0] = 1
    s.tenant[0, 10] = 79
    s.fired[0] = False
    s.fired[0, ALEX, 10] = True
    s.refinance[0] = s.bar[0] = s.divorce[0] = True
    s.deals[0] = 0
    s.suits[0] = False
    s.wear[0] = 1


def wages(p: dict, g: dict, s: SimpleNamespace) -> np.ndarray:
    """Sueldo neto real de cada mes. Todos cobran lo mismo el primer año; luego manda el oficio de cada uno."""
    years = np.arange(MONTHS) // 12
    shape = (years / (YEARS - 1)) ** 0.9
    top = np.array([g[f"{name}_top"] for name in NAMES]) * p["first_wage"] / 1400
    return p["first_wage"] + (top * s.careers - p["first_wage"])[:, :, None] * shape


def quota(debt: np.ndarray, rate: np.ndarray, left: np.ndarray) -> np.ndarray:
    """La cuota mensual del sistema francés."""
    r = np.maximum(rate, 1e-4) / 12
    return np.where(debt > 0, debt * r / (1 - (1 + r) ** -np.maximum(left, 1)), 0)


def play(p: dict, u: np.ndarray, g: dict, scripted: bool = True) -> SimpleNamespace:
    n, fire = len(u), bool(p["firewall"])
    s = luck(p, u)
    video = np.zeros(n, bool)
    if scripted:
        script(s, g)
        video[0] = True
    pay = wages(p, g, s)
    level = np.ones(n)  # nivel de precios: 1 el primer día
    z = lambda: np.zeros(n)  # noqa: E731
    cash = np.zeros((n, 5))
    fund, basis = np.zeros((n, 5)), np.zeros((n, 5))  # valor real del fondo y lo que costó, en euros de entonces
    lent, owed = z(), z()  # lo que Rodrigo le debe a Jymmy, en euros de entonces
    club, club_nacho = z(), z()
    pot, cards, peak, broke, win, declared = z(), z(), z(), np.zeros(n, bool), z(), z()
    price = np.array([g["flat_a"], g["flat_b"], g["flat_c"]])
    value, debt, own = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3), bool)
    since = np.zeros((n, 3))
    private, empty = z(), np.zeros((n, 3))
    estate, sanction, gained = z(), np.ones(n), z()
    due_suit = np.zeros((n, 5))  # mes en que se pierde cada pleito
    bond = np.full(n, 10)
    off = np.zeros((n, 5))  # meses que le quedan de paro a cada uno
    did = {k: np.zeros(n, bool) for k in ("invited", "scammed", "rescued", "suv", "seized", "option", "bar", "sued", "broke_ruben")}
    keys = ("income", "living", "tax", "quota", "flow", "net")
    h = {k: np.zeros((n, MONTHS, 5)) for k in keys}
    h |= {k: np.zeros((n, MONTHS)) for k in ("bond", "level", "alex_bank", "installments", "rent_gap")}
    before = np.zeros((n, 5))
    rows = np.arange(n)
    worst, seen = 0.0, {}

    def leave(who: int, amount: np.ndarray) -> None:
        """Vende fondo por ese importe real y paga el impuesto del ahorro de lo que se gana."""
        share = np.divide(amount, fund[:, who], out=np.zeros(n), where=fund[:, who] > 0)
        gain = np.maximum(amount * level - share * basis[:, who], 0)
        tax[:, who] += scale(gain, SAVINGS_BRACKETS, SAVINGS_RATES) / level
        basis[:, who] *= 1 - share
        fund[:, who] -= amount

    def enter(who: int, amount: np.ndarray) -> None:
        fund[:, who] += amount
        basis[:, who] += amount * level
        cash[:, who] -= amount

    for t in range(MONTHS):
        m, y = t + 1, t // 12
        pi = (1 + s.inflation[:, y]) ** (1 / 12)
        level = level * pi
        bill = (1 + np.maximum(s.euribor[:, y] - 0.002, 0)) ** (1 / 12) / pi  # las Letras
        moved = np.zeros((n, 5))  # lo que cambia el patrimonio sin pasar por el libro de caja

        # 1. Cambian los precios
        start = cash.copy()
        cash[:, [JYMMY, ALEX, NACHO, RODRIGO]] /= pi[:, None]
        cash[:, RUBEN] *= bill
        moved += cash - start
        up = fund * s.equity[:, t][:, None]
        fund += up
        moved += up
        homes = value * ((1 + s.house[:, y]) ** (1 / 12) - 1)[:, None]
        value += homes
        moved[:, RODRIGO] += homes.sum(1)
        melt = club * (1 - 1 / pi)
        club -= melt
        moved[:, ALEX] -= melt
        melt = club_nacho * (1 - 1 / pi)
        club_nacho -= melt
        moved[:, NACHO] -= melt
        # las deudas van en euros de entonces: la inflación también se las come
        real_debt = (debt.sum(1) + private) / (level / pi)
        moved[:, RODRIGO] += real_debt - (debt.sum(1) + private) / level + lent / (level / pi) - lent / level
        moved[:, JYMMY] -= lent / (level / pi) - lent / level
        melt = cards * (1 - 1 / pi)
        cards -= melt
        moved[:, NACHO] += melt
        yearly = (g["ruben_clean"] + 0.6 * (s.house[:, y] - p["house_return"]) if fire else
                  g["ruben_clean"] + 1.6 * (s.house[:, y] - p["house_return"]) - 1.5 * np.maximum(s.euribor[:, y] - 0.035, 0))
        # la caza ya suma aparte cada ganga; que además su cartera rinda más es suerte, y solo la tiene en el vídeo
        yearly = np.where(video, g["ruben_clean"] if fire else g["ruben_hunt"], yearly)
        up = estate * ((1 + yearly) ** (1 / 12) - 1)
        estate += up
        moved[:, RUBEN] += up

        # 2. El libro de caja: ingresos, impuestos, gastos y cuotas
        wage = pay[:, :, t].copy()
        fresh = (s.fired[:, :, y]) & (t % 12 == 4) & (np.arange(5) != RUBEN)
        off = np.where(fresh, 8, np.maximum(off - 1, 0))
        jobless = off > 0
        if m >= TRADE:
            jobless[:, ALEX] = False
        if m >= 108:
            wage[:, RUBEN] *= s.business[:, y] * sanction
        extra = z() if m > 84 else np.full(n, g["alex_night"])
        wage[:, ALEX] += extra
        gross = gross_for(wage)
        income = np.where(jobless, 0.6 * gross, gross)
        wage = np.where(jobless, 12 * 0.6 * gross - np.maximum(12 * 0.6 * gross * 0.1, 0), 12 * wage) / 12
        tax = income - wage

        save = np.zeros((n, 5))
        base = p["first_wage"]
        save[:, JYMMY] = p["invest_share"] * base + p["raise_share"] * np.maximum(wage[:, JYMMY] - base, 0)
        if m <= 84:
            save[:, ALEX] = g["alex_save"]
        elif m < TRADE:
            save[:, ALEX] = g["alex_cf"] if fire else g["alex_slow"]
        else:
            save[:, ALEX] = g["alex_trade"] * wage[:, ALEX]
        save[:, NACHO] = np.where(broke, g["nacho_cf"] if fire else g["nacho_pay"], g["nacho_small"])
        phase = "save" if m <= 84 else "show" if m <= RESCUE else "cf" if fire else "storm" if m <= OPTION else "late"
        save[:, RODRIGO] = g[f"rodrigo_{phase}"] * wage[:, RODRIGO]
        save[:, RUBEN] = (g["ruben_save"] if m <= 131 else g["ruben_firm"]) * wage[:, RUBEN]
        save = np.where(jobless, 0, save)
        living = np.maximum(wage - save, 0)

        # Rodrigo: alquileres, comunidad, cuotas
        rate = s.euribor[:, y] + p["spread"]
        fails = own & (empty > 0)
        if t % 12 == 3 and m > 12:
            # con el Euríbor disparado y sin reserva, solo se salva `tenant_ok`; en un año corriente falla un inquilino de cada once
            hit = s.tenant[:, y] > 100 * np.where(s.euribor[:, y] > 0.04, p["tenant_ok"], 0.91)
            target = np.where(own[:, 1], 1, 0)
            strike = hit & own[rows, target]
            empty[rows[strike], target[strike]] = 9
            fails = own & (empty > 0)
            living[:, RODRIGO] += np.where(strike, g["levy"], 0)  # la derrama de la fachada
        rent = np.where(own & ~fails, value * g["rent"] / 12, 0).sum(1)
        keep = np.where(own, value * g["rent"] * 0.3 / 12, 0).sum(1)
        empty = np.maximum(empty - 1, 0)
        left = np.maximum(360 - (m - since), 1)
        parts = quota(debt, rate[:, None], left)
        interest = debt * rate[:, None] / 12
        principal = np.where(debt > 0, np.minimum(parts - interest, debt), 0)
        debt -= principal
        private_cost = private * 0.12 / 12
        dues = np.zeros((n, 5))
        dues[:, RODRIGO] = ((interest + principal).sum(1) + private_cost) / level
        taxable = np.maximum(rent - keep - interest.sum(1) / level, 0)
        income[:, RODRIGO] += rent
        living[:, RODRIGO] += keep
        tax[:, RODRIGO] += taxable * 0.4 * 0.3  # rendimiento neto con la reducción del alquiler de vivienda
        amort = np.zeros((n, 5))
        amort[:, RODRIGO] = principal.sum(1) / level

        # Nacho: apuestas, tarjetas y la resaca
        dues[:, NACHO] += cards * 0.24 / 12
        pays_back = np.minimum(cards, np.maximum(save[:, NACHO] - cards * 0.02, 0) if m > INVITE else 0)
        dues[:, NACHO] += pays_back
        amort[:, NACHO] = pays_back
        cards -= pays_back
        betting = ~broke
        old = pot.copy()
        multiple = s.bets[:, y] ** (1 / 12)
        if scripted:
            multiple[0] = 18 ** (1 / 3) if BOOM - 2 <= m <= BOOM else g["nacho_fade"] if m > BOOM else 1
        pot = np.where(betting, pot * multiple, pot)
        moved[:, NACHO] += pot - old
        win += np.where(betting, pot - old, 0)
        chase = betting & (peak > 3_000) & (pot < 0.6 * peak) & (m <= CLUB_IN)  # persigue lo perdido a crédito
        lost = np.where(chase, g["nacho_chase"], 0)
        cards += lost
        moved[:, NACHO] -= lost
        if t % 12 == 5:  # en junio se declara lo ganado el año anterior
            tax[:, NACHO] += np.where(betting, scale(np.maximum(declared, 0), SAVINGS_BRACKETS, SAVINGS_RATES), 0)
        if t % 12 == 11:
            declared, win = win, z()
        if m == 230:
            living[:, NACHO] += np.where(s.divorce, 9_000, 0)
        peak = np.maximum(peak, pot)

        # Rodrigo a los 32: el bonus y el todoterreno
        if m == BONUS:
            bonus = did["rescued"]
            income[:, RODRIGO] += np.where(bonus, 22_000 / 0.63, 0)
            tax[:, RODRIGO] += np.where(bonus, 22_000 / 0.63 - 22_000, 0)
            living[:, RODRIGO] += np.where(bonus, 16_000 + g["rodrigo_party"], 0)
            did["suv"] |= bonus
            bond -= np.where(bonus, 2, 0)

        # Jymmy rescata: vende en el suelo
        need = (cash[:, RODRIGO] < -0.8 * p["rescue"]) & own.any(1) & ~did["rescued"]
        if m == RESCUE and scripted:
            need[0] = not fire
        elif scripted:
            need[0] = False
        if m == RESCUE:
            seen["hole"] = float(cash[0, RODRIGO])
        give = need & (fund[:, JYMMY] > 1.5 * p["rescue"]) & (not fire)
        gift = np.where(give, p["rescue"], 0)
        if give.any():
            leave(JYMMY, gift)
        lent += gift * level
        did["rescued"] |= give

        # compras de pisos
        purchase = z()
        for k in range(3):
            if m < FLATS[k]:
                continue
            cost = price[k] * np.prod(1 + s.house[:, : y + 1], 1) ** 0.5
            cost = np.where(video, price[k], cost)
            wants = ~own[:, k] & (since[:, k] == 0) & (cash[:, RODRIGO] >= (p["deposit"] + p["purchase_tax"]) * cost + (6 * 1_000 if fire else 0)) & (m < 190)
            if k == 2:  # la entrada del tercero sale de ampliar la hipoteca del segundo
                wants = ~own[:, 2] & (since[:, 2] == 0) & own[:, 1] & (m == FLATS[2]) & (value[:, 1] > debt[:, 1] / level + g["extract"])
                debt[:, 1] += np.where(wants, g["extract"] * level, 0)
                left_over = np.where(wants, g["extract"] - (p["deposit"] + p["purchase_tax"]) * cost, 0)
                value[:, 1] += left_over * g["reform"]  # una parte se nota en el piso; el resto se va en la vida que aparenta
                living[:, RODRIGO] += left_over * (1 - g["reform"])
                cash[:, RODRIGO] += left_over * (1 - g["reform"])
                cash[:, RODRIGO] += np.where(wants, (p["deposit"] + p["purchase_tax"]) * cost, 0)
            own[:, k] |= wants
            since[:, k] = np.where(wants, m, since[:, k])
            value[:, k] = np.where(wants, cost, value[:, k])
            debt[:, k] = np.where(wants, (1 - p["deposit"]) * cost * level, debt[:, k])
            cash[:, RODRIGO] -= np.where(wants, p["deposit"] * cost, 0)
            purchase += np.where(wants, p["purchase_tax"] * cost, 0)
        tax[:, RODRIGO] += purchase

        # 3. La caza de Rubén
        take = np.zeros(n, bool)
        ruben_cash = cash[:, RUBEN] + estate
        if m == OPTION - 8 and not fire:  # el prestamista privado, con cláusula de opción
            signs = own[:, 1] & s.refinance & (value[:, 1] > debt[:, 1] / level + 60_000)
            private += np.where(signs, 20_000 * level, 0)
            cash[:, RODRIGO] += np.where(signs, 20_000, 0)
            living[:, RODRIGO] += np.where(signs, 20_000, 0)  # la obra se queda a medias
        if m == OPTION and not fire:
            risky = own[:, 1] & (private > 0) & (s.deals[:, 0] < 0.6)
            strike = (debt[:, 1] + private) / level  # lo que se debe
            take = risky & (ruben_cash > 0.35 * strike)
            gap = np.where(risky, value[:, 1] - strike, 0)
            seen |= {"value_b": float(value[0, 1]), "debt_b": float(debt[0, 1] / level[0])}
            moved[:, RODRIGO] -= gap
            gain = np.where(take, gap, 0)
            estate += gain
            gained += gain
            moved[:, RUBEN] += gain
            tax[:, RUBEN] += np.where(take, p["purchase_tax"] * strike, 0)
            debt[:, 1] = np.where(risky, 0, debt[:, 1])
            value[:, 1] = np.where(risky, 0, value[:, 1])
            own[:, 1] &= ~risky
            private = np.where(risky, 0, private)
            did["option"] |= take
            did["seized"] |= risky
            bond -= np.where(take, 3, 0)
            due_suit[:, 0] = np.where(take & s.suits[:, 0], m + 26, 0)
        for k, when in enumerate((202, 238, 268), start=1):  # y las gangas de fuera del grupo
            if m == when and not fire:
                deal = (s.deals[:, k] < 0.5) & (estate > 60_000) & ~video
                gain = np.where(deal, 0.35 * 200_000 * (0.5 + s.deals[:, k]), 0)
                estate += gain
                moved[:, RUBEN] += gain
                due_suit[:, k] = np.where(deal & s.suits[:, k], m + 26, 0)
        lose = (due_suit == m).any(1)
        if lose.any():  # se anula la compra, y vienen daños, costas y sanción del colegio
            bill_ = np.where(lose, 1.5 * np.maximum(gained, 70_000) + 45_000, 0)
            living[:, RUBEN] += bill_
            sanction = np.where(lose, 0.4, sanction)
            did["sued"] |= lose

        # 4. Se cierra el libro, al céntimo
        income, tax, living, dues = cents(income), cents(tax), cents(living), cents(dues)
        flow = cents(income - living - tax - dues)
        assert np.array_equal(np.rint(100 * income) - np.rint(100 * living) - np.rint(100 * tax) - np.rint(100 * dues), np.rint(100 * flow)), f"no cuadra el mes {m}"
        cash += flow

        # 5. Traspasos entre amigos y destino del dinero
        cash[:, RODRIGO] += gift  # Jymmy ya lo ha sacado del fondo
        back = np.where((lent > 0) & (m >= 156) & (m % 12 == 0), np.minimum(lent, p["rescue"] / 6), 0)
        lent -= back
        cash[:, RODRIGO] -= back / level
        cash[:, JYMMY] += back / level

        if m == CLUB_IN:
            stuck = (cards + 1 > pot) & (cards > 1_000)
            stuck |= video
            broke |= stuck
            cards += np.where(stuck, 4_000, 0)
            club_nacho = np.where(stuck, 4_000, 0.0)
        broke |= (cards > 1_000) & (pot < 500) & (m > CLUB_IN)
        if m == INVITE:
            bank = cash[:, ALEX] * level
            pays = (club_nacho > 0) & (bank >= 40_000) & (not fire)
            amount = np.where(pays, np.minimum(bank, 42_000) / level, 0)
            cash[:, ALEX] -= amount
            club += amount
            fee = np.where(pays, 4_200, 0)
            out_ = np.where(pays, club_nacho, 0)
            paid_off = np.minimum(cards, out_ + fee)
            cards -= paid_off
            cash[:, NACHO] += out_ + fee - paid_off
            moved[:, NACHO] += fee + np.where(pays, 0, -club_nacho)
            club_nacho = z()
            did["invited"] |= pays
        if m == COLLAPSE:
            falls = did["invited"] & (s.club > 100 * p["club_survives"])
            moved[:, ALEX] -= np.where(falls, club, 0)
            cash[:, ALEX] += np.where(falls, 0, club)
            club = z()
            did["scammed"] |= falls
            bond -= np.where(falls, 3, 0)

        spare = np.maximum(cash[:, JYMMY], 0)
        enter(JYMMY, spare)
        if m >= TRADE or fire:
            cushion = 6 * np.maximum(wage[:, ALEX] - save[:, ALEX], 0)
            enter(ALEX, np.maximum(cash[:, ALEX] - cushion, 0))
        # si se queda sin caja, tira del fondo; el impuesto sale del mes que viene
        for who in (JYMMY, ALEX):
            hole = np.minimum(np.maximum(-cash[:, who], 0), fund[:, who])
            share = np.divide(hole, fund[:, who], out=np.zeros(n), where=fund[:, who] > 0)
            basis[:, who] *= 1 - share
            fund[:, who] -= hole
            cash[:, who] += hole
        # Nacho: lo que ahorra va a la apuesta; cuando se arruina, a la hucha
        idle = cash[:, NACHO]
        to_pot = np.where(~broke, idle, 0)
        pot += to_pot
        cash[:, NACHO] -= to_pot
        short = np.minimum(pot, 0)
        pot -= short
        cards -= short
        hole = np.maximum(-cash[:, NACHO], 0)
        cards += hole
        cash[:, NACHO] += hole
        if fire and m > INVITE:
            enter(NACHO, np.where(cards < 1, np.maximum(cash[:, NACHO] - 6_000, 0), 0))
        excess = np.maximum(cards - 60_000, 0)  # a partir de ahí nadie le presta más: concurso y segunda oportunidad
        cards -= excess
        moved[:, NACHO] += excess
        # Rubén pasa a ladrillo lo que le sobra desde que tiene despacho
        if m > RESCUE:
            shift = cash[:, RUBEN] - 20_000 if m > RESCUE + 12 else z()
            estate += shift
            cash[:, RUBEN] -= shift

        # Rodrigo: si la mora pasa del límite, o rescate o subasta
        limit = -3_000 if fire else -0.95 * p["rescue"]
        for k in (2, 0, 1):
            sell = own[:, k] & (cash[:, RODRIGO] < limit) & ~(video & (not fire))
            if fire and k == 2 and m == CRISIS + 1:
                sell |= own[:, 2] & video
            if not sell.any():
                continue
            net = value[:, k] * (0.95 if fire else 1 - p["flat_discount"]) - debt[:, k] / level
            moved[:, RODRIGO] -= np.where(sell, value[:, k] * (0.05 if fire else p["flat_discount"]), 0)
            cash[:, RODRIGO] += np.where(sell, net, 0)
            value[:, k], debt[:, k] = np.where(sell, 0, value[:, k]), np.where(sell, 0, debt[:, k])
            own[:, k] &= ~sell
            did["seized"] |= sell & (not fire)

        # 6. El último mes de verdad: el bar del parque
        if m == BAR and not fire:
            buys = s.bar & (estate > 0.5 * 205_000)
            gain = np.where(buys, g["bar_value"] - 205_000, 0)
            estate += gain
            moved[:, RUBEN] += gain
            did["bar"] |= buys
            bond -= np.where(buys, 2, 0)
        if fire and m == 228:
            bond -= s.wear
        did["broke_ruben"] |= (cash[:, RUBEN] + estate) < 0

        # 7. Patrimonio, y comprobación contra el libro
        net = cash + fund
        net[:, JYMMY] += lent / level
        net[:, ALEX] += club
        net[:, NACHO] += pot - cards + club_nacho
        net[:, RODRIGO] += value.sum(1) - (debt.sum(1) + private + lent) / level
        net[:, RUBEN] += estate
        drift = np.abs(net - before - flow - amort - moved)
        worst = max(worst, float(drift.max()))
        assert worst < 0.05, f"el patrimonio del mes {m} no sale del libro: {NAMES[int(drift.max(0).argmax())]} {drift.max():.2f} € (mundo {int(drift.max(1).argmax())})"
        before = net
        for key, now in zip(keys, (income, living, tax, dues, flow, net)):
            h[key][:, t] = now
        h["bond"][:, t] = np.maximum(bond, 0)
        h["level"][:, t] = level
        h["alex_bank"][:, t] = (cash[:, ALEX] + club) * level
        h["installments"][:, t] = parts.sum(1) / level
        h["rent_gap"][:, t] = rent - keep - parts.sum(1) / level

    return SimpleNamespace(p=p, h=h, did=did, luck=s, bond=np.maximum(bond, 0), final=h["net"][:, -1], worst=worst, **seen)


def run(p: dict, u: np.ndarray) -> Run:
    if p["friends"] != len(NAMES) or p["months"] != MONTHS:
        raise SystemExit(f"Este tablero es de {len(NAMES)} amigos y {MONTHS} meses")
    w = play(p, u, GUION)
    net = w.h["net"]
    outcome = (net[:, :, JYMMY] <= net[:, :, RUBEN]).astype(int)
    return Run(outcome=outcome[:, -1], metric=w.final[:, JYMMY], settled=settled_step(outcome), steps=MONTHS, log=w)


def hundreds(x: float) -> int:
    """En pantalla los patrimonios van redondeados a cien euros."""
    return int(100 * np.floor(abs(float(x)) / 100 + 0.5))


def facts(run: Run, base: Run) -> dict:
    w, goal = run.log, run.log.p["goal"]
    n = lambda mask: int(np.sum(mask))  # noqa: E731
    low = w.h["net"].min(1)
    out = {
        "friends": ("Amigos", len(NAMES), "amigos"),
        "months": ("Meses de cada mundo", MONTHS, "meses"),
        "years": ("Años de cada mundo", YEARS, "años"),
        "worlds": ("Mundos simulados", len(w.final), "mundos"),
        "goal": ("La corona: patrimonio real que hay que tener a los cuarenta y cinco años", goal, "€"),
        "ruben_below": ("Mundos en que Rubén acaba por debajo de Jymmy", n(w.final[:, RUBEN] < w.final[:, JYMMY]), "mundos"),
        "ruben_sued": ("Mundos en que Rubén pierde un pleito", n(w.did["sued"]), "mundos"),
        "ruben_broke": ("Mundos en que Rubén llega a deber más de lo que tiene", n(low[:, RUBEN] < 0), "mundos"),
        "ruben_million": ("Mundos en que Rubén pasa del millón", n(w.final[:, RUBEN] > 1e6), "mundos"),
        "ruben_alone": ("Mundos en que Rubén se queda con algo de sus amigos y se queda sin ellos", n(w.did["option"] | w.did["bar"]), "mundos"),
        "rodrigo_seized": ("Mundos en que Rodrigo pierde un piso por ejecución", n(w.did["seized"]), "mundos"),
        "nacho_ruin": ("Mundos en que Nacho llega a deber más de lo que tiene", n(low[:, NACHO] < -1), "mundos"),
        "alex_scammed": ("Mundos en que Alex pierde los ahorros por la invitación de Nacho", n(w.did["scammed"]), "mundos"),
    }
    for i, name in enumerate(NAMES):
        out[f"{name}_crown"] = (f"Mundos en que {name.capitalize()} llega al medio millón", n(w.final[:, i] >= goal), "mundos")
        out[f"{name}_median"] = (f"Patrimonio final de {name.capitalize()} en el mundo del medio", hundreds(np.median(w.final[:, i])), "€")
    return out


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    """Los hitos de un mundo, en euros de hoy redondeados a cien."""
    w, t = run.log, trial
    net, level, p = w.h["net"][t], w.h["level"][t], w.p
    at = lambda who, month: hundreds(net[month - 1, who])  # noqa: E731
    ends = {name: at(i, MONTHS) for i, name in enumerate(NAMES)}
    out = {f"{name}_end": (f"Patrimonio de {name.capitalize()} a los cuarenta y cinco años", ends[name], "€") for name in NAMES}
    out |= {
        "bond": ("Hilos de amistad al final", int(w.bond[t]), "hilos"),
        "seed": ("Semilla publicada", 202606, "semilla"),
        "first_wage": ("Primer sueldo neto de los cinco", p["first_wage"], "€/mes"),
        "idle_loss": ("Poder de compra que pierde en veinticinco años el dinero parado en una cuenta", round(100 * (1 - 1 / float(level[-1]))), "%"),
    }
    if p["firewall"]:
        return out
    before = base.log.h["net"][t]
    out |= {
        "alex_bank": ("Lo que ve Alex en la aplicación del banco a los veintiséis años", hundreds(w.h["alex_bank"][t, 83]), "€"),
        "alex_real": ("Y lo que compra de verdad", at(ALEX, 84), "€"),
        "alex_eaten": ("Lo que se ha comido la inflación", hundreds(w.h["alex_bank"][t, 83]) - at(ALEX, 84), "€"),
        "alex_after": ("Lo que le queda a Alex tras la estafa", at(ALEX, COLLAPSE), "€"),
        "alex_42": ("Alex a los cuarenta y dos años", at(ALEX, 275), "€"),
        "jymmy_drop": ("Lo que le quita a Jymmy la primera caída", hundreds(net[35, JYMMY] * (1 - float(np.prod(1 + w.luck.equity[t, 36:42])))), "€"),
        "nacho_stake": ("Lo que mete Nacho en el token", hundreds(before[BOOM - 4, NACHO]), "€"),
        "nacho_boom": ("Nacho a los veintidós años", at(NACHO, BOOM), "€"),
        "nacho_debt": ("Lo que debe Nacho a los veintisiete", at(NACHO, NACHO_LOW), "€"),
        "nacho_multiple": ("Por cuánto se multiplica el token", 18, "veces"),
        "club_stake": ("Lo que Nacho mete en el club", 4_000, "€"),
        "club_ticket": ("Lo que tiene que traer el invitado, como mínimo", 40_000, "€"),
        "club_fee": ("Comisión de Nacho por traer a Alex", 4_200, "€"),
        "club_die": ("Dado del club", int(w.luck.club[t]), "de 100"),
        "club_odds": ("Hasta qué número se salva Alex", round(100 * p["club_survives"]), "de 100"),
        "tenant_die": ("Dado de la crisis de los pisos", int(w.luck.tenant[t, 10]), "de 100"),
        "tenant_odds": ("Hasta qué número se salva Rodrigo", round(100 * p["tenant_ok"]), "de 100"),
        "jymmy_peak": ("Jymmy justo antes de la gran caída", 1000 * round(at(JYMMY, CRISIS) / 1000), "€"),
        "jymmy_floor": ("Jymmy en lo más hondo", 1000 * round(at(JYMMY, 131) / 1000), "€"),
        "rescue": ("Lo que presta Jymmy a Rodrigo", p["rescue"], "€"),
        "rescue_grown": ("Lo que serían ese dinero un año después, sin sacarlo del fondo", hundreds(p["rescue"] * float(np.prod(1 + w.luck.equity[t, RESCUE:BONUS]))), "€"),
        "rebound": ("Lo que sube la bolsa en el año siguiente", round(100 * (float(np.prod(1 + w.luck.equity[t, RESCUE:BONUS])) - 1)), "%"),
        "crash_1": ("Primera caída de la bolsa", round(100 * (1 - float(np.prod(1 + w.luck.equity[t, 36:42])))), "%"),
        "crash_2": ("Segunda caída de la bolsa", round(100 * (1 - float(np.prod(1 + w.luck.equity[t, 125:131])))), "%"),
        "crash_3": ("Tercera caída de la bolsa, al final", round(100 * (1 - float(np.prod(1 + w.luck.equity[t, 298:300])))), "%"),
        "euribor": ("Euríbor en la crisis", round(100 * float(w.luck.euribor[t, 10]), 1), "%"),
        "gap_two_flats": ("Lo que pone Rodrigo cada mes de su bolsillo con dos pisos", round(-float(w.h["rent_gap"][t, 83])), "€/mes"),
        "storm_quota": ("Lo que le suben a Rodrigo las cuotas de los tres pisos", round(float(w.h["installments"][t, 121] - w.h["installments"][t, 118])), "€/mes"),
        "bonus": ("Bonus limpio de Rodrigo", 22_000, "€"),
        "suv": ("Entrada del todoterreno", 16_000, "€"),
        "ruben_letras": ("Rubén en Letras del Tesoro a los treinta y un años", at(RUBEN, 131), "€"),
        "jymmy_43": ("Jymmy cuando le cae la corona, a los cuarenta y tres", at(JYMMY, 282), "€"),
        "jymmy_44": ("Jymmy a los cuarenta y cuatro", at(JYMMY, 288), "€"),
        "jymmy_cushion": ("Lo que le sobra a los cuarenta y cuatro", at(JYMMY, 288) - p["goal"], "€"),
        "jymmy_short": ("Lo que le falta a Jymmy para la corona", p["goal"] - ends["jymmy"], "€"),
        "rodrigo_44": ("Rodrigo a los cuarenta y cuatro años", at(RODRIGO, 288), "€"),
        "bar_price": ("Lo que piden por el bar", 190_000, "€"),
        "bar_paid": ("Lo que paga Rubén por el bar", 205_000, "€"),
    }
    if t == 0:
        free = play({**p, "firewall": 1}, np.full((1, draws(p)), 0.5), GUION).h["net"][0, -1, JYMMY]
        out |= {
            "flat": ("Lo que vale el mejor piso de Rodrigo a los treinta y cuatro", hundreds(w.value_b), "€"),
            "flat_debt": ("Lo que debe de hipoteca", hundreds(w.debt_b), "€"),
            "flat_strike": ("Precio de la opción: lo que se debe en total", hundreds(w.debt_b) + 20_000, "€"),
            "private_loan": ("Préstamo privado", 20_000, "€"),
            "flat_gain": ("Lo que captura Rubén con el piso", hundreds(w.value_b - w.debt_b - 20_000), "€"),
            "jymmy_free": ("Jymmy, sin aquel rescate", hundreds(free), "€"),
            "rescue_cost": ("Lo que le ha costado a Jymmy el rescate", hundreds(free) - ends["jymmy"], "€"),
        }
    return out


def events(run: Run, trial: int) -> list[dict]:
    """La historia para la pantalla: una línea con la mesa y una por mes, con los cinco patrimonios en euros de hoy."""
    w, t = run.log, trial
    lines = [{"kind": "mesa", "names": list(NAMES), "months": MONTHS, "goal": w.p["goal"], "firewall": int(w.p["firewall"]),
              "dice": [int(w.luck.club[t]), int(w.luck.tenant[t, 10])]}]
    low, bits = w.h["net"].min(1), lambda mask: "".join("1" if x else "0" for x in mask)  # noqa: E731
    lines.append({"kind": "mil", "jymmy": bits(w.final[:, JYMMY] >= w.p["goal"]), "ruben": bits(w.final[:, RUBEN] < w.final[:, JYMMY]),
                  "rodrigo": bits(w.did["seized"]), "nacho": bits(low[:, NACHO] < -1)})  # en cuáles de los mil mundos pasa cada cosa
    for k in range(MONTHS):
        lines.append({"kind": "mes", "m": k + 1, "net": [round(float(v)) for v in w.h["net"][t, k]], "bank": round(float(w.h["alex_bank"][t, k])),
                      "bond": int(w.h["bond"][t, k])})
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
