"""Cinco autónomos contra Hacienda: cinco amigos, veinte trimestres y las reglas fiscales españolas de 2027, contadas mes a mes.

Hay dos partes y un solo libro contable, `ledger`:

- LA CALLE (`street`): los cinco amigos del vídeo. Sus fechas, sus ventas y las constantes de GUION están puestas a mano para contar
  una historia, y el vídeo lo dice. Lo que paga cada uno, en cambio, sale de aplicar las reglas.
- LOS MIL (`crowd`): mil autónomos honrados distintos, sorteados con la semilla: ventas, gastos, clientes que tardan, facturas que no se
  cobran y cartas de Hacienda. Los recuentos «de cada mil» salen de aquí, y dependen de supuestos nuestros que van en el informe.

De las normas salen los tipos, los plazos y los recargos; de la Memoria 2024 de los tribunales económico-administrativos, cuántas
reclamaciones se ganan. Cuántos clientes no pagan o cuántas cartas llegan son supuestos, y la prueba de estrés los mueve un 20 %.

Simplificaciones: reglas de 2027 los cinco años, euros constantes, territorio común, sin retenciones en factura, sin familia a cargo y
con la escala de IRPF estatal y autonómica de referencia. Cada mes se cierra el libro al céntimo; si no cuadra, el modelo se para.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202608
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [0]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "a5eb369fd00b3a6bf39fba120031e92e390e2a1a9998f5cbf8d9fc690fef7277"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "friends", "label": "Amigos", "value": 5, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "months", "label": "Meses de cada partida", "value": 60, "unit": "meses", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "start", "label": "Ahorros con que empieza cada amigo", "value": 15000, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "vat", "label": "Tipo general del IVA", "value": 0.21, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": False},
    {"parameter": "social", "label": "Tipo de cotización de los autónomos, con el MEI", "value": 0.316, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": False},
    {"parameter": "advance", "label": "Pago a cuenta del IRPF cada trimestre", "value": 0.19, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": False},
    {"parameter": "threshold", "label": "Ventas al año por debajo de las que Europa permite no cobrar IVA", "value": 85000, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "sales", "label": "Ventas al mes de un autónomo típico, sin IVA", "value": 2900, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "costs", "label": "Gastos del negocio sobre las ventas", "value": 0.3, "unit": "parte", "integer": False, "bounds": [0, 0.9], "stressed": True},
    {"parameter": "living", "label": "Parte de lo que le queda limpio que gasta en vivir", "value": 0.92, "unit": "parte", "integer": False, "bounds": [0.5, 0.97], "stressed": True},
    {"parameter": "cushion", "label": "Colchón de caja al empezar, en meses de gastos", "value": 3, "unit": "meses", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "business_clients", "label": "Parte de sus clientes que son empresas", "value": 0.55, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "pay_delay", "label": "Meses que tarda en pagar una empresa", "value": 2, "unit": "meses", "integer": True, "bounds": [0, 12], "stressed": True},
    {"parameter": "default_rate", "label": "Probabilidad de que un año un cliente deje una factura sin pagar", "value": 0.12, "unit": "al año", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "default_size", "label": "Tamaño de esa factura, en meses de ventas", "value": 3, "unit": "meses", "integer": True, "bounds": [1, 24], "stressed": True},
    {"parameter": "audit_rate", "label": "Probabilidad de que un año llegue una comprobación", "value": 0.08, "unit": "al año", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "audit_size", "label": "Lo que reclama la carta, con la sanción", "value": 2500, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "overturned", "label": "Reclamaciones que gana el ciudadano", "value": 0.412, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "lawyer", "label": "Lo que cuesta defenderse", "value": 900, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "tear_months", "label": "Meses que tarda el tribunal", "value": 17, "unit": "meses", "integer": True, "bounds": [1, 60], "stressed": True},
    {"parameter": "missed_rate", "label": "Probabilidad de no ver a tiempo una carta electrónica", "value": 0.05, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "paperwork", "label": "Gestoría que se ahorra al mes sin liquidar IVA", "value": 30, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "consumers_jymmy", "label": "Clientes de Jymmy que no se deducen el IVA", "value": 0.4, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": False},
    {"parameter": "franchise", "label": "Franquicia europea de IVA encendida", "value": 0, "unit": "0 o 1", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "four_rules", "label": "Las cuatro reglas encendidas", "value": 0, "unit": "0 o 1", "integer": True, "bounds": [0, 1], "stressed": False},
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
MONTHS, YEARS = 60, 5

PARAMETERS = (
    "friends", "months", "start", "vat", "social", "advance", "threshold", "sales", "costs", "living", "cushion", "business_clients",
    "pay_delay", "default_rate", "default_size", "audit_rate", "audit_size", "overturned", "lawyer", "tear_months", "missed_rate", "paperwork",
    "consumers_jymmy", "franchise", "four_rules",
)
OUTCOMES = (
    ("respira", "Nunca se queda a cero", "cooperates"),
    ("ahogo", "Se queda a cero algún mes y sigue abierto", "observes"),
    ("cierra", "Cierra antes de cinco años", "breaks"),
)
METRIC = ("Dinero en el banco a los cinco años", "€")
CLAIM = ("Con un negocio viable, la mayoría llega a los cinco años sin quedarse nunca a cero; los demás se ahogan o cierran", "respira", (50, 100))
COUNTRY = None
VARIANTS = (
    ("europa", "El clon europeo: franquicia de IVA hasta 85.000 €", {"franchise": 1}),
    ("reglas", "La página nueva: cuatro reglas", {"four_rules": 1}),
)

# ---------- Las normas ----------
# Rendimiento neto mensual hasta el que llega cada tramo, y su base mínima (tablas de 2025, que se repiten en 2026 y 2027)
BRACKETS = np.array([670, 900, 1_166.70, 1_300, 1_500, 1_700, 1_850, 2_030, 2_330, 2_760, 3_190, 3_620, 4_050, 6_000, np.inf])
BASES = np.array([653.59, 718.95, 849.67, 950.98, 960.78, 960.78, 1_143.79, 1_209.15, 1_274.51, 1_356.21, 1_437.91, 1_519.61, 1_601.31, 1_732.03, 1_928.10])
GENERIC = 0.07  # gastos genéricos que se restan antes de mirar el tramo
FLAT_RATE, MEI = 80.0, 0.01  # la tarifa plana del primer año, y el MEI, que va aparte sobre la base del primer tramo general
WAGE = round(1_286 * 14 / 12, 2)  # salario mínimo de 2027 en doce pagas: es también la base mínima del autónomo societario
SCALE = ((12_450, 0.19), (20_200, 0.24), (35_200, 0.30), (60_000, 0.37), (300_000, 0.45), (np.inf, 0.47))
PERSONAL, HARD, HARD_MAX = 5_550, 0.05, 2_000  # mínimo personal y gastos de difícil justificación
SANCTION, AGREED, PROMPT = 0.5, 0.30, 0.40  # sanción leve; reducción por conformidad y por pronto pago (art. 188 LGT): solo sobre la sanción
INTEREST = 0.040625
FORCED = 0.20  # recargo de apremio ordinario
UNANSWERED = (300, 1_500)  # primer y segundo requerimiento sin contestar, con actividad económica (art. 203.5 LGT)
HOME_SHARE, HOME_ROOM, HOME_FLAT = 0.30, 12, 80  # art. 30 LIRPF: el 30 % de la parte de casa que ocupa la mesa
VATABLE = 0.7  # parte de los gastos que lleva IVA deducible
OVERDRAFT = 3_000  # lo que aguanta el banco en rojo antes de que haya que cerrar

# ---------- La calle: fechas del vídeo, en meses desde enero de 2027 ----------
UNPAID, UNPAID_DUE, LATE_FORM = 33, 34, 40  # Jymmy: factura, día 20 de octubre y formulario fuera de plazo
CAR_LETTER, REGULARISED = 34, 36  # Alex
SECOND_NOTICE, RODRIGO_OUT = 21, 22
NACHO_CAUGHT = 33
ACT, RULING = 43, 60  # el acta de Jymmy y el día en que contesta el tribunal
JOB, JOB_COSTS = 1_000, 372  # la instalación de Alex, con IVA, y lo que cuesta hacerla
CAR = 410  # lo que gasta Alex al mes en el coche
OFFICE = 160  # el despacho por horas de Rodrigo
PROJECT, ACT_TOTAL, VERIFACTU = 14_000, 8_200, 1_400
DICE = {"dehu": 91, "nacho": 99, "tear": 38}
# lo que gasta cada uno para vivir, los sobres de Nacho y los informes de Rodrigo, en euros al mes: los busca `calibrate`
GUION = {"alex_life": 1352.80, "jymmy_life": 1757.77, "ruben_life": 1517.95, "nacho_party": 1515.02, "nacho_life": 476.91, "nacho_hidden": 2166.31, "rodrigo_report": 694.89}
TARGET = {"alex": 14_200, "jymmy": 29_400, "ruben": 118_600, "rodrigo": -6_400, "nacho": -21_300}  # los finales que pide la historia
NACHO_BILL, NACHO_SAVED = 46_800, 18_000  # el acta entera, y lo que presume de haber ahorrado en dos años


def cents(x):
    return np.round(np.asarray(x, float) + 1e-9, 2)


def quota(yield_month, rate: float) -> np.ndarray:
    """Cuota mensual por ingresos reales, con la base mínima del tramo."""
    return cents(BASES[np.searchsorted(BRACKETS, np.asarray(yield_month, float) * (1 - GENERIC), side="left")] * rate)


def flat_quota() -> float:
    return float(cents(FLAT_RATE + MEI * BASES[3]))


def income_tax(yield_year) -> np.ndarray:
    """IRPF de un año con la escala general y el mínimo personal."""
    y = np.maximum(np.asarray(yield_year, float), 0)
    y = y - np.minimum(HARD * y, HARD_MAX)
    scale = lambda base: sum(np.clip(base - low, 0, high - low) * rate for (high, rate), low in zip(SCALE, (0, *(h for h, _ in SCALE[:-1]))))  # noqa: E731
    return cents(np.maximum(scale(y) - scale(PERSONAL), 0))


def signed(tax, sanction):
    """Lo que se paga firmando: la cuota entera y la sanción con sus dos rebajas."""
    return cents(tax + sanction * (1 - AGREED) * (1 - PROMPT))


def grinder(p: dict) -> dict:
    """Los 1.000 € de Alex, cuchilla a cuchilla."""
    jobs = 54 / 12  # 54.000 € al año, IVA incluido
    net = JOB / (1 + p["vat"])
    fee = float(quota((net - JOB_COSTS) * jobs, p["social"])) / jobs
    left = net - JOB_COSTS - fee
    return {"vat": JOB - net, "costs": JOB_COSTS, "quota": fee, "tax": p["advance"] * left, "left": left * (1 - p["advance"]), "after_vat": net, "after_costs": net - JOB_COSTS, "after_quota": left}


def ledger(p: dict, life: SimpleNamespace, rules: str) -> SimpleNamespace:
    """El libro de n autónomos durante sesenta meses. `rules`: españa, caja (solo cambia cuándo se paga el IVA), europa o reglas.

    life.base        lo que factura cada mes, sin IVA
    life.collected   de eso, lo que cobra cada mes
    life.costs       gastos del negocio, sin IVA; life.denied, los que Hacienda no deja restar
    life.consumers   parte de sus clientes que no puede deducirse el IVA: a esos, sin IVA, les sigue cobrando el mismo precio final
    life.extra       pagos sueltos que no son impuestos; life.fines, los que se lleva la Administración
    """
    n = len(life.base)
    # la franquicia es voluntaria: entra quien no pasa del umbral y sale ganando con ella
    small = life.base.reshape(n, YEARS, 12).sum(2).max(1) < p["threshold"]
    worth = p["vat"] * (life.collected.sum(1) * life.consumers - life.costs.sum(1) * VATABLE) + p["paperwork"] * MONTHS > 0
    free = np.full(n, rules in ("europa", "reglas")) & small & worth
    on_cash = rules != "españa"
    vat = np.where(free, 0, p["vat"])[:, None]
    gain = np.where(free, p["vat"] * life.consumers, 0)[:, None]  # el precio final no cambia: lo que era IVA se queda en casa
    base, collected = cents(life.base * (1 + gain)), cents(life.collected * (1 + gain))
    input_vat = cents(life.costs * VATABLE * p["vat"])
    costs = life.costs + np.where(free[:, None], input_vat, 0) - np.where(free, p["paperwork"], 0)[:, None]  # sin IVA que repercutir tampoco se deduce el soportado
    costs = cents(np.maximum(costs, 0))
    output = cents((collected if on_cash else base) * vat)
    due_vat = output - np.where(free[:, None], 0, input_vat)

    yields = base - costs + life.denied - life.written_off  # lo que mira Hacienda, antes de cuotas
    by_year = lambda x: x.reshape(n, YEARS, 12).sum(2)  # noqa: E731
    fee = quota(by_year(yields) / 12, p["social"])
    if rules == "reglas":
        fee = np.where(by_year(yields) / 12 < WAGE, 0, fee)
    fee[:, 0] = np.minimum(fee[:, 0], flat_quota())
    fees = np.repeat(fee, 12, axis=1)
    fees = np.where(np.isnan(life.own_quota), fees, life.own_quota)
    taxable = by_year(yields - fees)
    owed_tax = income_tax(taxable)

    cash = life.start.astype(float).copy()
    alive = np.ones(n, bool)
    closed = np.full(n, MONTHS + 1)
    carry, paid, quarter_vat, so_far = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    refund = np.zeros(n)
    keys = ("cash", "vat", "fees", "tax", "fines", "net_in", "out")
    h = {k: np.zeros((n, MONTHS)) for k in keys}
    for t in range(MONTHS):
        m = t + 1
        income = cents(collected[:, t] * (1 + vat[:, 0]))
        quarter_vat += due_vat[:, t]
        so_far += yields[:, t] - fees[:, t]
        pay_vat, pay_tax = np.zeros(n), np.zeros(n)
        if t % 12 == 5 and t > 12 - 1:  # la renta de junio
            pay_tax += refund
        if m % 3 == 1 and m > 1 or m == MONTHS:  # el día 20 (y el 30 de enero); el último trimestre se cierra con la partida
            settle = carry + quarter_vat - (due_vat[:, t] if m < MONTHS else 0)
            pay_vat = np.maximum(settle, 0)
            carry = np.minimum(settle, 0)
            quarter_vat = due_vat[:, t].copy() if m < MONTHS else np.zeros(n)
            year = (t - 1) // 12 if m < MONTHS else YEARS - 1
            now = so_far - ((yields[:, t] - fees[:, t]) if m < MONTHS else 0)
            advance = np.maximum(p["advance"] * now - paid, 0)
            pay_tax += advance
            paid += advance
            if m % 12 == 1:  # se cierra el año: en junio se ajusta
                refund = owed_tax[:, year] - paid
                paid = np.zeros(n)
                so_far = yields[:, t] - fees[:, t]
            if m == MONTHS:
                pay_tax += owed_tax[:, year] - paid
                pay_vat += carry  # el IVA que quedara a favor se devuelve al cerrar
        pay_vat, pay_tax = cents(pay_vat), cents(pay_tax)
        spend = cents(costs[:, t] + np.where(free, 0, input_vat[:, t]) + life.living[:, t] + life.extra[:, t])
        state = [pay_vat, cents(fees[:, t]), pay_tax, cents(life.fines[:, t])]
        flow = cents((income + life.other[:, t] - spend - sum(state)) * alive)
        assert np.array_equal(np.rint(100 * flow), np.rint(100 * income + 100 * cents(life.other[:, t]) - 100 * spend - sum(np.rint(100 * s) for s in state)) * alive), f"no cuadra el mes {m}"
        cash = cents(cash + flow)
        for k, v in zip(keys, (cash, state[0] * alive, state[1] * alive, state[2] * alive, state[3] * alive, income * alive, spend * alive)):
            h[k][:, t] = v
        stop = alive & ((cash < -OVERDRAFT) & life.can_close | (life.stop == m))
        closed[stop] = m
        alive &= ~stop
    total = {k: h[k].sum(1) for k in ("vat", "fees", "tax", "fines")}
    state = sum(total.values())
    other = (cents(life.other) * (np.arange(1, MONTHS + 1)[None, :] <= closed[:, None])).sum(1)
    gap = np.abs(life.start + h["net_in"].sum(1) + other - h["out"].sum(1) - state - cash).max()
    assert gap < 0.01, f"el dinero que entra y el que sale no dan el saldo final: {gap}"
    # lo que ve el Estado entero: el IVA que repercute a empresas se lo deducen ellas, y el soportado que no se deduce se queda en Hacienda
    open_ = np.arange(1, MONTHS + 1)[None, :] <= closed[:, None]
    final_vat = np.where(free[:, None], input_vat, output * life.consumers[:, None])
    public = (final_vat * open_).sum(1) + total["fees"] + total["tax"] + total["fines"]
    return SimpleNamespace(h=h, cash=cash, state=state, public=public, total=total, closed=closed, free=free, yields=yields, taxable=taxable, fee=fee)


def blank(n: int) -> SimpleNamespace:
    z = lambda: np.zeros((n, MONTHS))  # noqa: E731
    return SimpleNamespace(
        base=z(), collected=z(), costs=z(), denied=z(), written_off=z(), extra=z(), fines=z(), living=z(), other=z(), own_quota=np.full((n, MONTHS), np.nan),
        consumers=np.zeros(n), start=np.zeros(n), can_close=np.zeros(n, bool), stop=np.full(n, MONTHS + 1),
    )


# ---------- La calle ----------
def street(p: dict, rules: str, g: dict, sign: bool = False) -> SimpleNamespace:
    """Los cinco amigos con sus fechas. `sign`: Jymmy firma el acta en vez de reclamar."""
    new = rules == "reglas"
    life = blank(5)
    life.start[:] = p["start"]
    at = lambda m: m - 1  # noqa: E731

    # Alex: 54.000 € al año de particulares, IVA incluido
    net_job = JOB / (1 + p["vat"])
    life.base[ALEX] = 54_000 / 12 / (1 + p["vat"])
    life.costs[ALEX] = JOB_COSTS * 54 / 12
    life.consumers[ALEX] = 1
    life.living[ALEX] = g["alex_life"]
    if new:
        life.denied[ALEX] = CAR / 2  # un porcentaje fijo del coche, sin preguntar por el domingo
        car_bill = extra_quota = 0.0
    else:
        life.denied[ALEX, at(CAR_LETTER) :] = CAR
        first = life.base[ALEX, 0] - life.costs[ALEX, 0]
        real = float(quota(first + CAR, p["social"]))  # sin el coche, el tramo de verdad es otro
        guess = float(quota(0, p["social"]))  # el tramo más bajo, el que eligió al estimar
        life.own_quota[ALEX, 12:24] = guess
        extra_quota = float(cents((real - guess) * 12))
        years = (12 * (first - flat_quota()), 12 * (first - guess))
        missing = sum(float(income_tax(y + 12 * CAR) - income_tax(y)) for y in years)
        car_bill = float(signed(missing, SANCTION * missing) + cents(missing * INTEREST * 1.5))
        life.fines[ALEX, at(CAR_LETTER)] = car_bill
        life.fines[ALEX, at(REGULARISED)] = extra_quota

    # Jymmy: 3.500 € al mes; un proyecto de cuatro meses que no cobra
    life.base[JYMMY] = PROJECT / 4
    life.base[JYMMY, at(30) : at(UNPAID)] = 0
    life.base[JYMMY, at(UNPAID)] = PROJECT
    life.consumers[JYMMY] = p["consumers_jymmy"]
    life.costs[JYMMY] = 350
    life.costs[JYMMY, 0] += VERIFACTU
    life.living[JYMMY] = g["jymmy_life"]
    life.extra[JYMMY, at(39)] = 35  # el burofax
    life.written_off[JYMMY, at(LATE_FORM)] = PROJECT * (1 + (p["vat"] * p["consumers_jymmy"] if rules in ("europa", "reglas") else 0))  # en renta, la factura perdida se resta a los seis meses
    tax = ACT_TOTAL / (1 + SANCTION)
    if sign:
        life.fines[JYMMY, at(ACT)] = signed(tax, ACT_TOTAL - tax)
    elif not new:
        life.extra[JYMMY, at(ACT)] = 60  # el seguro de caución de la cuota; la sanción queda suspendida sola

    # Rubén: solo empresas, y cobra antes de entregar
    life.base[RUBEN] = 5_600
    life.costs[RUBEN] = 800
    life.living[RUBEN] = g["ruben_life"]

    # Rodrigo: una sociedad con cuatro informes en veintidós meses
    life.stop[RODRIGO] = RODRIGO_OUT if not new else MONTHS + 1
    life.costs[RODRIGO, :RODRIGO_OUT] = 220
    life.extra[RODRIGO, :RODRIGO_OUT] = OFFICE
    life.extra[RODRIGO, 0] += 3_100
    for m in (7, 10, 14, 17):
        life.base[RODRIGO, at(m)] = g["rodrigo_report"]
    life.own_quota[RODRIGO, :RODRIGO_OUT] = float(cents(WAGE * p["social"])) if not new else 0
    life.own_quota[RODRIGO, RODRIGO_OUT:] = 0
    if not new:
        life.fines[RODRIGO, at(SECOND_NOTICE)] = sum(UNANSWERED) * (1 + FORCED)

    # Nacho: una parte con factura y otra en un sobre
    life.base[NACHO] = 1_400
    life.costs[NACHO] = 14_000 / 12
    life.consumers[NACHO] = 1
    life.living[NACHO, : at(NACHO_CAUGHT)] = g["nacho_party"]  # la tele, las cenas…
    life.living[NACHO, at(NACHO_CAUGHT) :] = g["nacho_life"]  # …y después, lo justo
    life.other[NACHO, : at(NACHO_CAUGHT)] = g["nacho_hidden"]
    months = NACHO_CAUGHT - 1
    hidden = g["nacho_hidden"] / (1 + p["vat"])
    shown = 1_400 - 14_000 / 12
    vat_tax = months * (g["nacho_hidden"] - hidden) + months / 12 * float(income_tax(12 * (shown + hidden)) - income_tax(12 * shown))
    nacho_bill = float(cents(vat_tax * (1 + 1.0 + INTEREST * months / 24)))  # con ocultación y facturas falsas, la sanción sube al 100 %
    life.fines[NACHO, at(NACHO_CAUGHT)] = nacho_bill

    # lo cobrado: todo en el mes, salvo la factura que nadie paga
    life.collected = life.base.copy()
    life.collected[JYMMY, at(UNPAID)] = 0
    w = ledger(p, life, rules)
    w.life = life
    w.facts = {"car_bill": car_bill, "extra_quota": extra_quota, "nacho_bill": nacho_bill, "act_signed": float(signed(tax, ACT_TOTAL - tax)), "act_tax": tax, "act_sanction": ACT_TOTAL - tax, "net_job": net_job}
    return w


def calibrate(p: dict) -> dict:
    """Busca las constantes de la historia: con ellas, los cinco acaban donde pide el guion. Todo es lineal o casi, así que basta la secante."""
    g = dict(alex_life=900, jymmy_life=1_200, ruben_life=1_500, nacho_life=900, nacho_party=1_000, nacho_hidden=2_000, rodrigo_report=600)

    def solve(key, value, goal, a, b):
        fa, fb = value({**g, key: a}) - goal, value({**g, key: b}) - goal
        for _ in range(60):
            if abs(fb) < 0.005 or fa == fb:
                break
            a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
            fb = value({**g, key: b}) - goal
        g[key] = round(float(b), 2)

    solve("nacho_hidden", lambda c: street(p, "españa", c).facts["nacho_bill"], NACHO_BILL, 1_800, 2_200)
    solve("nacho_party", lambda c: street(p, "españa", c).h["cash"][NACHO, 23], p["start"] + NACHO_SAVED, 900, 1_600)
    for i, (name, key) in enumerate(zip(NAMES, ("alex_life", "jymmy_life", "ruben_life", "rodrigo_report", "nacho_life"))):
        solve(key, lambda c, i=i: street(p, "españa", c).cash[i], TARGET[name], 0.9 * g[key], 1.1 * g[key])
    return g


# ---------- Los mil ----------
LUCK = ("sales", "costs", "clients", "delay", "cushion")
PER_YEAR = ("default", "when", "audit", "amount1", "amount2", "won", "missed", "month")


def draws(p: dict) -> int:
    return 2 * len(LUCK) + len(PER_YEAR) * YEARS


def crowd(p: dict, u: np.ndarray, rules: str) -> SimpleNamespace:
    n, cut = len(u), 2 * len(LUCK)
    z = dict(zip(LUCK, (np.sqrt(-2 * np.log(1 - u[:, 0:cut:2])) * np.cos(2 * np.pi * u[:, 1:cut:2])).T))
    y = dict(zip(PER_YEAR, u[:, cut : cut + len(PER_YEAR) * YEARS].reshape(n, len(PER_YEAR), YEARS).transpose(1, 0, 2)))
    new = rules == "reglas"
    life = blank(n)
    sales = p["sales"] * np.exp(0.40 * z["sales"])
    share = np.clip(p["costs"] * np.exp(0.25 * z["costs"]), 0.08, 0.6)
    business = np.clip(p["business_clients"] + 0.25 * z["clients"], 0, 1)
    delay = np.clip(np.rint(p["pay_delay"] * np.exp(0.4 * z["delay"])), 0, 6).astype(int)
    season = 1 + 0.18 * np.sin(2 * np.pi * (np.arange(MONTHS) + 1) / 12)
    life.base = sales[:, None] * season[None, :]
    life.costs = np.repeat((sales * share)[:, None], MONTHS, 1)
    life.consumers = 1 - business

    # lo que queda después de impuestos en un año normal, y de eso, lo que se lleva para vivir: sobre el papel, todos son viables
    year = 12 * sales * (1 - share)
    fee = 12 * quota(year / 12, p["social"])
    after = (year - fee - income_tax(year - fee)) / 12
    viable = after * (1 - p["living"]) > 0
    life.living = np.repeat((after * p["living"])[:, None], MONTHS, 1)
    life.start = p["cushion"] * np.exp(0.5 * z["cushion"]) * (after * p["living"] + sales * share)
    life.can_close = np.ones(n, bool)

    # clientes que tardan y facturas que no se cobran: solo entre empresas
    b2b, b2c = life.base * business[:, None], life.base * (1 - business)[:, None]
    unpaid = np.zeros((n, MONTHS))
    for k in range(YEARS):
        hit = (y["default"][:, k] < p["default_rate"]) & (business > 0.05)
        m = 12 * k + np.floor(12 * y["when"][:, k]).astype(int)
        for back in range(int(round(p["default_size"]))):
            ok = hit & (m - back >= 0)
            unpaid[np.flatnonzero(ok), (m - back)[ok]] = 1
    lost = b2b * unpaid
    good = b2b - lost
    life.collected = b2c.copy()
    for d in range(7):
        rows = delay == d
        life.collected[rows, d:] += good[rows, : MONTHS - d]
    if rules == "españa":  # a los seis meses se recupera el IVA, para quien no se equivoca en ningún trámite
        fixed = y["missed"].mean(1) > p["missed_rate"]
        back = np.zeros((n, MONTHS))
        back[:, 7:] = lost[:, :-7] * p["vat"]
        life.other += np.where(fixed[:, None], back, 0)
    life.written_off[:, 6:] = lost[:, :-6]

    # las cartas de Hacienda: firmar o pelear, lo que salga menos caro
    log = {k: np.zeros((n, YEARS), bool) for k in ("got", "signed", "fought", "won", "unfair", "missed")}
    paid_unfair = np.zeros(n)
    for k in range(YEARS):
        m = 12 * k + np.floor(12 * y["month"][:, k]).astype(int)
        i = np.arange(n)
        got = (y["audit"][:, k] < p["audit_rate"]) & (k > 0)
        amount = p["audit_size"] * np.exp(0.7 * np.sqrt(-2 * np.log(1 - y["amount1"][:, k])) * np.cos(2 * np.pi * y["amount2"][:, k]))
        unfair = y["won"][:, k] < p["overturned"]
        easy = signed(amount, SANCTION * amount)
        fight = p["lawyer"] + 0.02 * amount * p["tear_months"] / 12 + (1 - p["overturned"]) * amount * (1 + SANCTION) * (1 + INTEREST * p["tear_months"] / 12)
        if new:  # si gana, le devuelven las costas; y la sanción por un error formal no existe la primera vez
            fight = (1 - p["overturned"]) * (p["lawyer"] + amount * (1 + INTEREST * p["tear_months"] / 12))
            easy = amount
        short = life.start < amount  # sin colchón nadie avala la cuota
        accepts = (easy <= fight) | (short & (not new))
        for key, now in (("got", got), ("signed", got & accepts), ("fought", got & ~accepts), ("won", got & ~accepts & unfair), ("unfair", got & unfair)):
            log[key][:, k] = now
        life.fines[i, m] += np.where(got & accepts, easy, 0)
        life.extra[i, m] += np.where(got & ~accepts, p["lawyer"] * (0 if new else 1), 0)
        end = m + int(p["tear_months"])
        late = got & ~accepts & ~unfair & (end < MONTHS)
        life.fines[i[late], end[late]] += amount[late] * (1 if new else 1 + SANCTION) + (p["lawyer"] if new else 0)
        paid_unfair += np.where(got & accepts & unfair, easy, 0)
        slip = y["missed"][:, k] < p["missed_rate"]
        log["missed"][:, k] = slip
        life.fines[i, m] += np.where(slip & (not new), UNANSWERED[0] * (1 + FORCED), 0)
    w = ledger(p, life, rules)
    w.life, w.log, w.viable, w.paid_unfair, w.delay, w.business = life, SimpleNamespace(**log), viable, paid_unfair, delay, business
    w.low = np.where(np.arange(1, MONTHS + 1)[None, :] <= w.closed[:, None], w.h["cash"], np.inf).min(1)
    return w


def rules_of(p: dict) -> str:
    return "reglas" if p["four_rules"] else "europa" if p["franchise"] else "españa"


def run(p: dict, u: np.ndarray) -> Run:
    if p["friends"] != len(NAMES) or p["months"] != MONTHS:
        raise SystemExit(f"Este tablero es de {len(NAMES)} amigos y {MONTHS} meses")
    rules = rules_of(p)
    w = crowd(p, u, rules)
    w.p, w.rules = p, rules
    w.street = street(p, rules, GUION)
    w.stifled = (w.low < 0) & (crowd(p, u, "caja").low >= 0) if rules == "españa" else np.zeros(len(u), bool)
    dry = np.minimum.accumulate(w.h["cash"], 1) < 0
    gone = np.arange(1, MONTHS + 1)[None, :] >= w.closed[:, None]
    outcome = np.where(gone, 2, np.where(dry, 1, 0))
    return Run(outcome=outcome[:, -1], metric=w.cash, settled=settled_step(outcome), steps=MONTHS, log=w)


def hundreds(x) -> int:
    return int(round(float(x), -2))


def euro(x) -> int:
    return int(round(float(x)))


def facts(run: Run, base: Run) -> dict:
    """Los mil autónomos, contados."""
    w, l, old = run.log, run.log.log, base.log
    n = lambda mask: int(np.sum(mask))  # noqa: E731
    pct = lambda part, whole: round(100 * n(part) / max(n(whole), 1))  # noqa: E731
    shut = lambda r: n(r.outcome == 2)  # noqa: E731
    return {
        "friends": ("Amigos", len(NAMES), "amigos"),
        "years": ("Años de cada vida", YEARS, "años"),
        "months": ("Meses de cada vida", MONTHS, "meses"),
        "quarters": ("Trimestres de cada vida", MONTHS // 3, "trimestres"),
        "worlds": ("Autónomos simulados", len(w.cash), "autónomos"),
        "viable": ("Autónomos con un negocio que da para vivir, sobre el papel", n(w.viable), "autónomos"),
        "trouble": ("Autónomos que se quedan a cero o cierran", n(run.outcome > 0), "autónomos"),
        "stifled": ("Autónomos que se quedan a cero solo por adelantar el IVA de facturas sin cobrar", n(w.stifled), "autónomos"),
        "letters": ("Cartas de Hacienda que reclaman dinero", n(l.got), "cartas"),
        "unfair": ("Cartas que un tribunal anularía", n(l.unfair), "cartas"),
        "unfair_signed_pct": ("De las cartas que un tribunal anularía, las que se firman y se pagan", pct(l.unfair & l.signed, l.unfair), "%"),
        "fought": ("Cartas que llegan al tribunal", n(l.fought), "cartas"),
        "lost_by_state_pct": ("De las que llegan al tribunal, las que pierde Hacienda", pct(l.won, l.fought), "%"),
        "median": ("Dinero al final del autónomo del medio", hundreds(np.median(w.cash)), "€"),
        "public": ("Lo que recauda la Administración por autónomo en cinco años, de media", hundreds(w.public.mean()), "€"),
        "public_drop_pct": ("Lo que baja esa recaudación", round(100 * (1 - w.public.mean() / old.public.mean())), "%"),
        "closed_drop_pct": ("Lo que bajan los cierres", round(100 * (1 - shut(run) / max(shut(base), 1))), "%"),
    }


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    """La calle de los cinco, que es la misma en todos los ensayos: no se sortea."""
    p, w, old = run.log.p, run.log.street, base.log.street
    cash, state, f = w.h["cash"], w.state, w.facts
    out = {f"{name}_end": (f"Dinero de {name.capitalize()} a los cinco años", hundreds(cash[i, -1]), "€") for i, name in enumerate(NAMES)}
    out |= {f"{name}_state": (f"Lo que ha ingresado {name.capitalize()} en Hacienda y la Seguridad Social", hundreds(state[i]), "€") for i, name in enumerate(NAMES)}
    out |= {f"{name}_{key}": (f"{label} de {name.capitalize()} en cinco años", hundreds(w.total[key][i]), "€") for i, name in enumerate(NAMES) for key, label in (("vat", "IVA"), ("fees", "Cuotas"), ("tax", "IRPF"), ("fines", "Actas y sanciones"))}
    out |= {
        "seed": ("Semilla publicada", 202608, "semilla"),
        "state_total": ("Lo que ingresan los cinco en cinco años", hundreds(state.sum()), "€"),
        "jymmy_extra": ("Lo que acaba teniendo Jymmy de más", hundreds(cash[JYMMY, -1] - old.h["cash"][JYMMY, -1]), "€"),
        "alex_extra": ("Lo que acaba teniendo Alex de más", hundreds(cash[ALEX, -1] - old.h["cash"][ALEX, -1]), "€"),
        "alex_times": ("Por cuánto se multiplica el dinero de Alex", round(float(cash[ALEX, -1] / old.h["cash"][ALEX, -1]), 1), "veces"),
        "jymmy_up_pct": ("Lo que sube el dinero de Jymmy", round(100 * float(cash[JYMMY, -1] / old.h["cash"][JYMMY, -1] - 1)), "%"),
    }
    if p["franchise"] or p["four_rules"]:
        return out
    g = grinder(p)
    home = HOME_ROOM / HOME_FLAT
    bulb = 100 * home * HOME_SHARE
    out |= {f"grind_{k}": (f"Los {JOB} € de Alex: {label}", round(g[k], 2), "€") for k, label in (("vat", "IVA"), ("after_vat", "lo que queda sin IVA"))}
    out |= {f"grind_{k}": (f"Los {JOB} € de Alex: {label}", int(g[k]) if k.startswith(("left", "after")) else euro(g[k]), "€") for k, label in (
        ("costs", "piezas, gasoil, seguro y gestoría"), ("after_costs", "lo que queda tras los gastos"), ("quota", "cuota de autónomos"), ("after_quota", "lo que queda tras la cuota"), ("tax", "adelanto del IRPF"), ("left", "lo que llega a casa"))}
    signs = street(p, "españa", GUION, True)
    out |= {
        "job": ("Lo que paga el vecino por la instalación, con IVA", JOB, "€"),
        "start": ("Ahorros de cada uno", euro(p["start"]), "€"),
        "quota_first": ("Cuota con tarifa plana y MEI", round(flat_quota(), 2), "€/mes"),
        "rodrigo_quota": ("Cuota mínima de un autónomo societario", round(float(cents(WAGE * p["social"])), 2), "€/mes"),
        "rodrigo_office": ("Gestoría de Rodrigo", 220, "€/mes"),
        "rodrigo_fixed": ("Gastos fijos de Rodrigo cada mes", euro(WAGE * p["social"] + 220 + OFFICE), "€/mes"),
        "rodrigo_notary": ("Lo que paga Rodrigo por montar la sociedad", 3_100, "€"),
        "rodrigo_empty": ("Meses que tarda Rodrigo en hacer su primera factura", 6, "meses"),
        "rodrigo_lost": ("Lo que ha perdido Rodrigo al llegar a su segundo agosto", hundreds(p["start"] - cash[RODRIGO, 18]), "€"),
        "rodrigo_reports": ("Informes que vende Rodrigo", 4, "informes"),
        "rodrigo_out": ("Mes en que cierra Rodrigo", RODRIGO_OUT, "mes"),
        "rodrigo_fine": ("Los dos requerimientos sin contestar, con el recargo", euro(sum(UNANSWERED) * (1 + FORCED)), "€"),
        "rodrigo_debt": ("Agujero de Rodrigo al cerrar", -hundreds(cash[RODRIGO, -1]), "€"),
        "verifactu": ("Lo que paga Jymmy por el programa de facturas", VERIFACTU, "€"),
        "room": ("Metros de la habitación de Jymmy", HOME_ROOM, "m²"),
        "flat": ("Metros del piso", HOME_FLAT, "m²"),
        "room_pct": ("Parte del piso que ocupa el despacho", round(100 * home), "%"),
        "bill": ("Recibo de la luz", 100, "€"),
        "bulb": ("Lo que se puede restar del recibo", round(bulb, 2), "€"),
        "bulb_saved": ("Lo que se ahorra de verdad", round(bulb * 0.30, 2), "€"),
        "alex_year": ("Lo que factura Alex al año, con IVA", 54_000, "€"),
        "alex_life": ("Lo que le queda a Alex al mes para vivir", hundreds(GUION["alex_life"]), "€/mes"),
        "alex_car": ("Lo que cuesta al mes el coche de Alex", CAR, "€/mes"),
        "alex_car_bill": ("Lo que reclaman a Alex por el coche", hundreds(f["car_bill"]), "€"),
        "alex_quota_bill": ("Cuotas atrasadas de Alex", hundreds(f["extra_quota"]), "€"),
        "alex_hours": ("Horas de trabajo en cinco años, a sesenta por semana", 60 * 52 * YEARS, "horas"),
        "nacho_saved": ("Lo que presume Nacho de haber ahorrado en dos años", hundreds(cash[NACHO, 23] - p["start"]), "€"),
        "nacho_bill": ("El acta de Nacho", hundreds(f["nacho_bill"]), "€"),
        "nacho_debt": ("Lo que debe Nacho al final", -hundreds(cash[NACHO, -1]), "€"),
        "project": ("Lo que factura Jymmy por el proyecto, sin IVA", PROJECT, "€"),
        "project_months": ("Meses que le lleva", 4, "meses"),
        "project_vat": ("El IVA de esa factura", euro(PROJECT * p["vat"]), "€"),
        "burofax": ("El burofax", 35, "€"),
        "act": ("Lo que reclama Hacienda a Jymmy", ACT_TOTAL, "€"),
        "act_tax": ("De eso, la cuota", euro(f["act_tax"]), "€"),
        "act_sanction": ("De eso, la sanción", euro(f["act_sanction"]), "€"),
        "act_signed": ("Lo que paga Jymmy si firma", euro(f["act_signed"]), "€"),
        "act_saved": ("Lo que rebaja de verdad firmar", ACT_TOTAL - euro(f["act_signed"]), "€"),
        "act_bail": ("El seguro de caución", 60, "€"),
        "jymmy_signs_end": ("Dinero de Jymmy a los cinco años, si firma", hundreds(signs.h["cash"][JYMMY, -1]), "€"),
        "tear_months": ("Meses que tarda el tribunal", RULING - ACT, "meses"),
        "jymmy_month": ("Lo que factura Jymmy al mes, sin IVA", 3_500, "€/mes"),
        "ruben_month": ("Lo que factura Rubén al mes, sin IVA", 5_600, "€/mes"),
        "tear_need": ("Hasta qué número gana Jymmy: lo que gana quien reclama", int(100 * p["overturned"]), "de 100"),
        "die_faces": ("Caras del dado", 100, "caras"),
        **{f"die_{k}": (f"Dado: {k}", v, "de 100") for k, v in DICE.items()},
    }
    return out


def events(run: Run, trial: int) -> list[dict]:
    """La historia para la pantalla: la salida, los mil y una línea por mes de la calle."""
    w, s, l = run.log, run.log.street, run.log.log
    bits = lambda mask: "".join("1" if x else "0" for x in mask)  # noqa: E731
    paid = np.cumsum(sum(s.h[k] for k in ("vat", "fees", "tax", "fines")), 1)
    lines = [
        {"kind": "salida", "names": list(NAMES), "months": MONTHS, "start": euro(w.p["start"]), "rules": w.rules, "dice": list(DICE.values())},
        {"kind": "mil", "destino": "".join(str(int(x)) for x in run.outcome), "iva": bits(w.stifled), "firma": bits((l.unfair & l.signed).any(1)), "gana": bits(l.won.any(1))},
    ]
    for t in range(MONTHS):
        lines.append({
            "kind": "mes", "m": t + 1, "caja": [euro(v) for v in s.h["cash"][:, t]], "fisco": [euro(v) for v in paid[:, t]],
            "golpe": [euro(sum(s.h[k][i, t] for k in ("vat", "tax", "fines"))) for i in range(5)], "abierto": bits(s.closed > t + 1),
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
