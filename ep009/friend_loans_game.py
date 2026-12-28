"""Un año de préstamos entre amigos: cuatro préstamos verbales de 900 € a sesenta días, mil grupos y las mismas semillas para cada regla.

Hay dos partes:

- LOS MIL (`lend`): mil grupos sorteados con la semilla. Jymmy presta lo mismo a Alex, Rodrigo, Nacho y Rubén, y cada día se decide quién
  cobra, quién sufre un imprevisto, quién contesta y quién paga. Todos los recuentos «de cada mil» salen de aquí.
- LA PARTIDA (`STORY`): el grupo que se ve de cerca en el vídeo. Sus pagos y sus fechas están puestos a mano para contar una historia
  que se entienda, y el vídeo lo dice. No entra en ningún recuento.

Quien debe paga cuando le pesa más la amistad, la culpa y lo que dirán que el dolor de soltar un dinero que ya siente suyo (aversión a la
pérdida, `lambda_loss`). La culpa se gasta con las semanas de silencio. Todos los pesos de PROFILES son supuestos nuestros, no medidas: la
única cifra tomada de un estudio es la aversión a la pérdida. La prueba de estrés mueve cada supuesto un 20 % arriba y abajo.

Lo que se cuenta como devuelto es dinero: un favor no devuelve euros.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202609
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [0]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "f94d2e04893e6c86c7467d06980f6f0062b995fc65ea3866e405e1a258412ef6"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "friends", "label": "Amigos a los que se presta", "value": 4, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "days", "label": "Días de cada partida", "value": 365, "unit": "días", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "loan", "label": "Lo que se presta a cada uno", "value": 900, "unit": "€", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "term", "label": "Plazo prometido", "value": 60, "unit": "días", "integer": True, "bounds": [30, 120], "stressed": True},
    {"parameter": "lambda_loss", "label": "Aversión a la pérdida", "value": 1.95, "unit": "veces", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "f_0", "label": "Peso de la amistad al empezar", "value": 1, "unit": "índice", "integer": False, "bounds": [0.1, 9], "stressed": True},
    {"parameter": "shock_prob", "label": "Imprevistos: probabilidad al mes", "value": 0.18, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "status_spending_priority", "label": "Prioridad de gastar en que te vean", "value": 0.6, "unit": "índice", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "guilt_memory", "label": "Días que tarda en gastarse la culpa", "value": 60, "unit": "días", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "nacho_win", "label": "Probabilidad de que a Nacho le salga bien una apuesta", "value": 0.3, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "favor_claim", "label": "Lo que Rubén dice que valen sus favores, de media", "value": 675, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "emergency_day", "label": "Día de la emergencia de Jymmy", "value": 180, "unit": "día", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "emergency", "label": "Lo que cuesta la emergencia", "value": 1400, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "late_fee", "label": "Recargo barato por retraso", "value": 0, "unit": "del préstamo", "integer": False, "bounds": [0, 1], "stressed": False},
    {"parameter": "halve", "label": "Perdonar la mitad el día 240", "value": 0, "unit": "sí o no", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "formal_cut", "label": "Ultimátum por escrito el día 240", "value": 0, "unit": "sí o no", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "three_dates", "label": "Tres fechas escritas por quien pide", "value": 0, "unit": "sí o no", "integer": True, "bounds": [0, 1], "stressed": False},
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



NAMES = ("alex", "rodrigo", "nacho", "ruben")
LABELS = ("Alex", "Rodrigo", "Nacho", "Rubén")
ALEX, RODRIGO, NACHO, RUBEN = range(4)
DAYS, PAYDAYS, NOTES = 365, 12, 24

PARAMETERS = (
    "friends", "days", "loan", "term", "lambda_loss", "f_0", "shock_prob", "status_spending_priority", "guilt_memory", "nacho_win", "favor_claim",
    "emergency_day", "emergency", "late_fee", "halve", "formal_cut", "three_dates",
)
OUTCOMES = (
    ("pierde", "Acaba el año con dinero perdido", "breaks"),
    ("recupera", "Recupera los 3.600 €", "cooperates"),
)
METRIC = ("Dinero que no vuelve de los 3.600 € prestados", "€")
CLAIM = ("Quien presta de palabra a cuatro amigos, sin fechas escritas, acaba el año con dinero perdido en más de la mitad de los grupos", "pierde", (50, 100))
COUNTRY = None
VARIANTS = (
    ("multa", "Una cena, o un 5 %, por cada mes de retraso", {"late_fee": 0.05}),
    ("quita", "Perdonar la mitad el día 240", {"halve": 1}),
    ("corte", "Ultimátum por escrito el día 240", {"formal_cut": 1}),
    ("fechas", "Tres fechas escritas por quien pide", {"three_dates": 1}),
)
STRESSED_BAND = ("lambda_loss", "f_0", "shock_prob", "status_spending_priority")

# ---------- Los cuatro perfiles: supuestos nuestros ----------
#                 Alex Rodrigo Nacho Rubén
PROFILES = {
    "surplus": (330, 900, 230, 480),  # € que le sobran al mes
    "start": (40, 250, 210, 1_900),  # € en la cuenta cuando ya se ha gastado el préstamo
    "guilt": (2.15, 1.00, 1.05, 0.55),  # cuánto le pesa deber dinero
    "bond": (0.95, 0.75, 0.65, 0.45),  # cuánto le pesa esta amistad
    "image": (0.30, 1.35, 0.35, 0.75),  # cuánto le pesa que se sepa
    "status": (0.00, 1.00, 0.25, 0.10),  # cuánto gasta en que le vean
    "grip": (0.62, 0.92, 0.95, 1.22),  # cuánto le cuesta soltar el dinero
    "share": (0.80, 0.75, 0.50, 0.55),  # qué parte de su cuenta está dispuesto a mandar de una vez
    "answer": (0.92, 0.45, 0.60, 0.50),  # con qué frecuencia contesta a un mensaje
    "opt_out": (0.04, 0.22, 0.50, 0.58),  # cuántas veces se echa atrás al tener que escribir tres fechas
}
SHOCK = 320  # € de un imprevisto corriente
CROWDING = 0.45  # parte de la culpa que borra ponerle un precio barato al retraso
BRIDGE = 300  # el puente que Nacho le pide a Alex
FAVOR_COST = 90  # lo que costaría en el mercado lo que hace Rubén
BROKEN = 0.42  # por debajo de esta amistad, dejan de tratarse
YIELD = 0.62  # parte de lo que pide por sus favores que Jymmy acaba dando por buena
MIN_PAYMENT = 20

# ---------- La partida que se ve de cerca ----------
STORY = {  # día: (quién, euros)
    "verbal": ((29, ALEX, 280), (62, NACHO, 150), (96, ALEX, 180), (120, ALEX, 160), (182, NACHO, 100), (185, RODRIGO, 600), (186, ALEX, 280), (187, RUBEN, 300)),
    "fechas": tuple((d, i, 300) for d in (20, 40, 60) for i in range(4)),
}
STORY_BRIDGE = 62  # el día que Alex le deja 300 € a Nacho
STORY_NOTES = (30, 45, 60, 78, 92, 110, 125, 148, 160, 180, 200, 220, 240)  # los días que escribe Jymmy
STORY_ANSWERS = {ALEX: STORY_NOTES, NACHO: (30, 45, 60, 110, 180), RODRIGO: (45, 92), RUBEN: (45, 125)}
STORY_FACTS = {
    "seed": ("Semilla publicada", 202609, "semilla"),
    "bait": ("Lo que pide Rubén diez días antes", 50, "€"),
    "bait_before": ("Días entre el cebo y la petición grande", 10, "días"),
    "bait_hours": ("Horas que tarda en devolverlo", 11, "horas"),
    "bridge": ("Lo que Alex le deja a Nacho", BRIDGE, "€"),
    "nacho_first": ("Lo que Nacho le manda a Jymmy de ese puente", 150, "€"),
    "nacho_left": ("Lo que le queda a Nacho en la cuenta", 210, "€"),
    "nacho_small": ("Lo que manda Nacho en la emergencia", 100, "€"),
    "alex_saved": ("Lo que tenía apartado Alex", 400, "€"),
    "alex_extra": ("El recibo de más que le cae a Alex", 280, "€"),
    "rodrigo_wage": ("La nómina de Rodrigo", 2_400, "€"),
    "rodrigo_pays": ("Lo que transfiere Rodrigo en la emergencia", 600, "€"),
    "ruben_pays": ("Lo que ingresa Rubén en la emergencia", 300, "€"),
    "favor_cost": ("Lo que cuestan en el mercado los favores de Rubén", FAVOR_COST, "€"),
}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def draws(p: dict) -> int:
    return 4 * (6 + 3 * PAYDAYS + NOTES + 7) + PAYDAYS + 8


def cut(u: np.ndarray) -> SimpleNamespace:
    """Reparte los números de cada grupo: siempre los mismos para lo mismo, cambie la regla que cambie."""
    n, at = len(u), 0

    def take(*shape: int) -> np.ndarray:
        nonlocal at
        size = int(np.prod(shape))
        at += size
        return u[:, at - size : at].reshape(n, *shape)

    return SimpleNamespace(who=take(4, 6), shock=take(4, PAYDAYS), pay=take(4, PAYDAYS), income=take(4, PAYDAYS), note=take(4, NOTES), once=take(4, 7), bet=take(PAYDAYS), group=take(8))


def lend(p: dict, u: np.ndarray) -> SimpleNamespace:
    """El año entero de todos los grupos a la vez, día a día."""
    n, r, loan, term = len(u), cut(u), float(p["loan"]), int(p["term"])
    me = {k: np.array(v, float)[None, :] for k, v in PROFILES.items()}
    normal = lambda a, b: np.sqrt(-2 * np.log(1 - a)) * np.cos(2 * np.pi * b)  # noqa: E731
    rows = np.arange(n)
    dates, soft = bool(p["three_dates"]), p["late_fee"] > 0
    lam, prio = p["lambda_loss"], p["status_spending_priority"]

    surplus = me["surplus"] * np.exp(0.25 * normal(r.who[:, :, 0], r.who[:, :, 1]))
    nature = 0.45 * normal(r.who[:, :, 2], r.who[:, :, 3])  # dentro de cada perfil también hay de todo
    first_payday = 24 + np.floor(8 * r.who[:, :, 4]).astype(int)
    cash = np.repeat(me["start"], n, 0)
    # Nacho se juega el préstamo: o lo dobla o se queda con las sobras
    won = r.group[:, 0] < p["nacho_win"]
    won_day = 21 + np.floor(30 * r.group[:, 1]).astype(int)

    granted = np.ones((n, 4), bool)
    if dates:
        granted = r.once[:, :, 0] >= me["opt_out"]
    owed = np.where(granted, loan, 0.0)
    paid = np.zeros((n, 4))
    bond = p["f_0"] * np.exp(0.10 * normal(r.who[:, :, 5], r.once[:, :, 1])) - np.where(granted, 0, 0.05)
    broken = np.zeros((n, 4), bool)
    settled = np.full((n, 4), DAYS + 1)  # día en que queda todo devuelto
    last_paid = np.zeros((n, 4), int)
    reading, read_days = np.zeros((n, 4), bool), np.zeros((n, 4))
    forgiven = np.zeros((n, 4))
    dry = np.zeros((n, 4), int)  # la racha más larga, pasado el plazo, sin mandar nada
    partial30 = np.zeros((n, 4))
    bridge, bridge_open, bridge_day = np.zeros(n, bool), np.zeros(n, bool), np.full(n, DAYS + 1)
    next_note = np.full(n, 35)
    note_no = np.zeros(n, int)
    backfire = np.zeros(n, bool)
    favor_asked, favor_given = np.zeros(n, bool), np.zeros(n)
    halved, again = np.zeros((n, 4), bool), np.zeros((n, 4), bool)
    first_step = np.zeros((n, 4), bool)
    warned = np.zeros((n, 4), bool)  # el cortafuegos del primer tramo
    recovered = np.zeros((n, DAYS), bool)
    steps = (term // 3, 2 * term // 3, term)

    def decide(day: int, who: np.ndarray, luck: np.ndarray, ask, extra) -> np.ndarray:
        """Quién de los que pueden pagar hoy paga, y cuánto. `extra`: lo que empuja de más, por la ocasión."""
        nonlocal owed, paid, cash, bond, reading, last_paid
        amount = np.minimum(np.minimum(owed, ask), np.maximum(cash * me["share"], 0))
        quiet = np.maximum(day - np.maximum(last_paid, term * 0.5), 0)
        guilt = np.exp(-quiet / p["guilt_memory"])
        if soft and day > term:
            guilt = guilt * (1 - CROWDING)
        want = me["guilt"] * guilt + me["bond"] * np.clip(bond, 0, None) + nature + extra
        pain = lam * me["grip"] * np.sqrt(amount / 900) + prio * me["status"] * 1.15 + (0 if dates else 0.75 * (day < term - 3) * (me["guilt"] < 2))
        gives = who & (owed > 0) & ~broken & (amount >= MIN_PAYMENT) & (luck < sigmoid(2.6 * (want - pain)))
        got = np.where(gives, np.where(owed - amount < 5, owed, amount), 0)
        paid, owed, cash = paid + got, owed - got, cash - got
        bond = np.where(gives, np.minimum(bond + 0.06, 1.3), bond)
        reading = reading & ~gives
        last_paid = np.where(gives, day, last_paid)
        return got

    everyone = np.ones((n, 4), bool)
    for day in range(1, DAYS + 1):
        cash[:, NACHO] += np.where(won & (won_day == day), 0.55 * loan, 0)
        # las nóminas, los imprevistos y, el mismo día, la decisión de pagar
        since = day - first_payday
        k = since // 30
        payday = (since >= 0) & (since % 30 == 0) & (k < PAYDAYS)
        if payday.any():
            k = np.clip(k, 0, PAYDAYS - 1)
            pick = lambda a: np.take_along_axis(a, k[:, :, None], 2)[:, :, 0]  # noqa: E731
            hit = pick(r.shock) < p["shock_prob"]
            money = surplus * (0.7 + 0.6 * pick(r.income)) - np.where(hit, SHOCK * (0.6 + 0.8 * r.once[:, :, 2]), 0)
            money = money - prio * me["status"] * surplus
            cash = np.where(payday, np.maximum(cash + money, 0), cash)
            if day > 40:  # Nacho vuelve a intentarlo con lo que tenga
                stake = np.where(payday[:, NACHO], 0.4 * cash[:, NACHO], 0)
                lucky = r.bet[rows, k[:, NACHO]] < p["nacho_win"]
                cash[:, NACHO] += np.where(lucky, 0.6 * stake, -stake)
            if not dates or day > term:
                got = decide(day, payday & everyone, pick(r.pay), owed, np.where(warned, 0.55, 0))
                if day <= 31:
                    partial30 += got
        if dates and day in steps:  # las fechas las ha escrito quien debe: ni sorpresa ni sitio para excusas
            j = steps.index(day)
            due = owed - loan * (2 - j) / 3
            cash = cash + np.where(owed > 0, 0.22 * surplus, 0)  # lo tenía apartado: sabía la fecha
            decide(day, due > 1, r.once[:, :, 3 + j], np.ceil(np.maximum(due, 0)), 1.35)
            if j == 0:
                warned = granted & (last_paid < day)
                first_step = granted & ~warned
        # Nacho, al cumplir el plazo sin dinero, abre otro agujero en casa de Alex
        if day == term + 2 and not dates:
            asks = (owed[:, NACHO] > 0) & (cash[:, NACHO] < 400) & (r.group[:, 2] < 0.85)
            lends = asks & (cash[:, ALEX] + 0.6 * surplus[:, ALEX] >= BRIDGE * 0.5) & (r.group[:, 3] < 0.80)
            bridge = bridge_open = lends
            cash[:, ALEX] = np.where(lends, np.maximum(cash[:, ALEX] - BRIDGE, -BRIDGE), cash[:, ALEX])
            give = np.where(lends, np.minimum(BRIDGE / 2, owed[:, NACHO]), 0)
            paid[:, NACHO] += give
            owed[:, NACHO] -= give
            last_paid[:, NACHO] = np.where(lends, day, last_paid[:, NACHO])
        if day == term + 32:  # a los treinta días, ¿ha vuelto el puente?
            back = bridge_open & (cash[:, NACHO] > 350) & (r.group[:, 4] < 0.5)
            cash[:, ALEX] += np.where(back, BRIDGE, 0)
            cash[:, NACHO] -= np.where(back, BRIDGE, 0)
            bridge_open = bridge_open & ~back
        # la indirecta delante de todos: sin una fecha escrita, quien debe puede hacerse el ofendido
        if day == 45:
            owes = owed > 0
            hurt = owes & (r.once[:, :, 6] < (0.10 if dates else 1) * np.array([0.08, 0.62, 0.30, 0.55]))
            sides = hurt.sum(1) + (r.group[:, 5] < 0.45)
            backfire = hurt.any(1) & (sides >= 2)
            bond -= np.where(hurt, 0.09, 0)
            next_note = np.where(backfire, next_note + 25, next_note)  # la víctima pide perdón y tarda más en volver a escribir
        # los mensajes de Jymmy, y quién los deja en leído
        writes = (next_note == day) & (note_no < NOTES)
        if writes.any():
            q = np.minimum(note_no, NOTES - 1)
            luck = r.note[rows, :, q]
            quiet = np.maximum(day - np.maximum(last_paid, term * 0.5), 0)
            answers = luck < me["answer"] * (0.35 + 0.65 * np.exp(-quiet / p["guilt_memory"]))
            open_ = writes[:, None] & (owed > 0) & ~broken
            reading = np.where(open_, ~answers, reading)
            bond -= np.where(open_ & ~answers & (day > term), 0.035, 0)
            note_no = note_no + writes
            next_note = np.where(writes, np.maximum(day + 15, term if day < term else 0), next_note)
        # el pago en favores: Rubén intenta cambiar euros por gestos
        if day == 125 and not dates:
            favor_asked = (owed[:, RUBEN] > 0) & ~broken[:, RUBEN]
            yields = favor_asked & (r.group[:, 6] < 0.55)
            favor_given = np.where(yields, np.minimum(p["favor_claim"] * (2 + 2 * r.group[:, 7]) / 3 * YIELD, owed[:, RUBEN]), 0)
            owed[:, RUBEN] -= favor_given
            forgiven[:, RUBEN] += favor_given
            bond[:, RUBEN] -= np.where(favor_asked, 0.10, 0)
        # la emergencia de quien prestó
        if day == int(p["emergency_day"]) + 4:
            hard = p["emergency"] / 1_400
            cash[:, ALEX] += 180  # vende algo suyo
            decide(day, everyone, r.once[:, :, 3], owed, hard * (0.55 * me["bond"] + 0.95 * me["image"]))
        if day == 240 and (p["halve"] or p["formal_cut"]):
            left = (owed > 0) & ~broken
            if p["halve"]:  # la mitad hoy y lo olvidamos
                half = owed / 2
                before = paid.copy()
                cash = cash + 60
                decide(day, left, r.once[:, :, 4], half, 0.75)
                took = left & (paid > before)
                forgiven += np.where(took, owed, 0)
                owed = np.where(took, 0, owed)
                halved = left
                again = left & (r.once[:, :, 5] < np.array([0.10, 0.45, 0.62, 0.78]))  # vuelve a pedir o a incumplir: ha aprendido que se puede
                bond -= np.where(again, 0.38, 0)
            else:  # por escrito, con fecha, y contándolo a los demás si no se cumple
                bond -= np.where(left, 0.16, 0)
                decide(day, left, r.once[:, :, 4], owed, 0.45 + 1.25 * me["image"])
                warned = warned | left
        late = (owed > 0) & (day > term)
        dry = np.maximum(dry, np.where(late, day - np.maximum(last_paid, term), 0))
        bond -= np.where(late & (day - last_paid > 30), 0.0019, 0)
        read_days += reading & (owed > 0) & ~broken
        now = (bond < BROKEN) & ~broken & granted
        broken |= now
        settled = np.where(granted & (paid >= loan - 0.5) & (settled > DAYS), day, settled)
        recovered[:, day - 1] = (paid >= loan * granted - 0.5).all(1)
    full = granted & (paid >= loan - 0.5)
    lost = np.where(granted, loan - paid, 0)
    assert np.allclose(paid + owed + forgiven, loan * granted), "el dinero que vuelve, el que se debe y el que se perdona no suman lo prestado"
    return SimpleNamespace(
        p=p, u=u, granted=granted, paid=paid, owed=owed, lost=lost, full=full, settled=settled, broken=broken, read=read_days, dry=dry, partial30=partial30,
        bridge=bridge, bridge_open=bridge_open, backfire=backfire, favor=favor_given, halved=halved, again=again, first_step=first_step, recovered=recovered, term=term,
        delay=np.minimum(settled, DAYS) - term,
    )


def run(p: dict, u: np.ndarray) -> Run:
    if p["friends"] != len(NAMES) or p["days"] != DAYS:
        raise SystemExit(f"Este tablero es de {len(NAMES)} préstamos y {DAYS} días")
    w = lend(p, u)
    outcome = np.where(w.recovered, 1, 0)
    return Run(outcome=outcome[:, -1], metric=w.lost.sum(1), settled=settled_step(outcome), steps=DAYS, log=w)


def critical_day(w: SimpleNamespace) -> int:
    """Primer día sin un solo pago, pasado el plazo, desde el que se recupera todo y sin romper en menos de uno de cada cuatro préstamos."""
    clean = w.full & ~w.broken
    for d in range(1, DAYS - w.term):
        still = w.granted & (w.dry >= d)
        if still.sum() == 0 or clean[still].mean() < 0.25:
            return d
    raise SystemExit("no hay ningún día crítico de silencio")


def unpaid_pct(w: SimpleNamespace) -> int:
    return round(100 * float((w.granted & ~w.full).sum() / w.granted.sum()))


def ranking(w: SimpleNamespace) -> list[int]:
    """De mejor a peor pagador: por préstamos devueltos enteros y, a igualdad, por lo que se pierde."""
    return sorted(range(4), key=lambda i: (-int(w.full[:, i].sum()), float(w.lost[:, i].mean())))


def tens(x) -> int:
    return int(round(float(x), -1))


def facts(run: Run, base: Run) -> dict:
    """Los mil grupos, contados."""
    w, old = run.log, base.log
    n = len(w.paid)
    pct = lambda part, whole: round(100 * int(np.sum(part)) / max(int(np.sum(whole)), 1))  # noqa: E731
    selfish = [RODRIGO, NACHO, RUBEN]
    out = {
        "groups": ("Grupos simulados", n, "grupos"),
        "friends": ("Amigos a los que se presta", 4, "amigos"),
        "everyone": ("Amigos en el grupo", 5, "amigos"),
        "loan": ("Lo que se presta a cada uno", int(w.p["loan"]), "€"),
        "lent": ("Lo que se presta en cada grupo", int(4 * w.p["loan"]), "€"),
        "lent_all": ("Lo que se presta en los mil grupos", int(4 * w.p["loan"] * n), "€"),
        "loans": ("Préstamos que llegan a hacerse", int(w.granted.sum()), "préstamos"),
        "days": ("Días que dura cada partida", DAYS, "días"),
        "term": ("Días de plazo", w.term, "días"),
        "emergency": ("La emergencia de Jymmy", int(w.p["emergency"]), "€"),
        "emergency_day": ("Día de la emergencia", int(w.p["emergency_day"]), "día"),
        "mechanisms": ("Reglas distintas que se prueban sobre las mismas semillas", len(VARIANTS), "reglas"),
        "half": ("La mitad de un préstamo", int(w.p["loan"] / 2), "€"),
        "euros_perdidos_totales_media": ("Euros que no vuelven, de media, de los 3.600 €", tens(w.lost.sum(1).mean()), "€"),
        "amistades_rotas_media_de_4": ("Amistades rotas de cuatro, de media", round(float(w.broken.sum(1).mean()), 1), "amistades"),
        "impago_pct": ("Préstamos que no se devuelven enteros", unpaid_pct(w), "%"),
        "cobro_integro_pct": ("Préstamos que se devuelven enteros", 100 - unpaid_pct(w), "%"),
        "amistad_salvada_pct": ("Amistades que siguen en pie al acabar el año", 100 - round(100 * float(w.broken.mean())), "%"),
        "grupos_con_perdidas": ("Grupos que acaban el año con dinero perdido", int((~w.recovered[:, -1]).sum()), "grupos"),
        "backfire_reclamacion_publica_pct": ("Grupos en que reclamar en público se vuelve contra quien prestó", pct(w.backfire, np.ones(n)), "%"),
        "contagio_cadena_nacho_alex_pct": ("Grupos en que Nacho abre un agujero en el bolsillo de Alex y no lo cierra en un mes", pct(w.bridge_open, np.ones(n)), "%"),
        "selfish_cobro_pct": ("Préstamos que devuelven enteros Rodrigo y Rubén", pct(w.full[:, [RODRIGO, RUBEN]], w.granted[:, [RODRIGO, RUBEN]]), "%"),
    }
    for i, name in enumerate(NAMES):
        g = np.maximum(w.granted[:, i].sum(), 1)
        by = lambda d, i=i: int((w.granted[:, i] & (w.settled[:, i] <= d)).sum())  # noqa: E731
        out |= {
            f"{name}_dia60": (f"Grupos en que {LABELS[i]} lo ha devuelto todo el día 60", by(60), "grupos"),
            f"{name}_dia180": (f"Grupos en que {LABELS[i]} lo ha devuelto todo el día 180", by(180), "grupos"),
            f"{name}_dia365": (f"Grupos en que {LABELS[i]} lo ha devuelto todo al acabar el año", int(w.full[:, i].sum()), "grupos"),
            f"{name}_devuelto": (f"Lo que devuelve {LABELS[i]} de media", tens(w.paid[:, i].sum() / g), "€"),
            f"{name}_leido": (f"Días que {LABELS[i]} deja un mensaje en leído, de media", round(float(w.read[:, i].sum() / g)), "días"),
            f"{name}_rota_pct": (f"Amistades con {LABELS[i]} que se rompen", round(100 * float(w.broken[:, i].mean())), "%"),
            f"{name}_perdida": (f"Lo que se pierde de media con {LABELS[i]}", tens(w.lost[:, i].sum() / g), "€"),
        }
    if w.p["late_fee"] > 0:
        out["delta_dias_penalizacion_barata"] = ("Días de más que tardan Rodrigo, Nacho y Rubén", round(float((w.delay - old.delay)[:, selfish].mean())), "días")
    if w.p["halve"]:
        calc = [NACHO, RUBEN]
        out["reincidencia_tras_quita_50pct"] = ("De Nacho y Rubén perdonados a medias, los que vuelven a pedir o a incumplir", pct(w.again[:, calc], w.halved[:, calc]), "%")
    if w.p["three_dates"]:
        out["cobro_regla_3_fechas_pct"] = ("Préstamos devueltos enteros con la regla", 100 - unpaid_pct(w), "%")
        out["amistad_salvada_regla_pct"] = ("Amistades en pie con la regla", out["amistad_salvada_pct"][1], "%")
        out["se_echan_atras"] = ("Peticiones que se retiran al tener que escribir las fechas, de cada cien", pct(~w.granted, np.ones((n, 4))), "%")
        out["primer_tramo_pct"] = ("Préstamos con el primer tramo pagado a tiempo", pct(w.first_step, w.granted), "%")
    if run is base or w is old:
        band = {(k, c): lend({**w.p, k: min(max(w.p[k] * (1 + c), 0), 1 if k in ("shock_prob", "status_spending_priority") else 9)}, w.u) for k in STRESSED_BAND for c in (-0.2, 0.2)}
        spread = lambda f: (min(f(x) for x in band.values()), max(f(x) for x in band.values()))  # noqa: E731
        order = ranking(w)
        low, high = spread(unpaid_pct)
        a, b = spread(lambda x: tens(x.lost.sum(1).mean()))
        c, d = spread(critical_day)
        out |= {
            "pago_parcial_alex_dia30": ("Lo que adelanta Alex antes del día 30, en el grupo del medio", tens(np.median(w.partial30[:, ALEX][w.partial30[:, ALEX] > 0])), "€"),
            "dia_critico_silencio": ("Días sin un solo pago desde los que se cobra entero menos de una de cada cuatro veces", critical_day(w), "días"),
            "critical_pct": ("Umbral del día crítico", 25, "%"),
            "descuento_real_favores_ruben_euros": ("Lo que recortan los favores de Rubén a quien cede", tens(w.favor[w.favor > 0].mean()), "€"),
            "ceden_favores_pct": ("Grupos en que Jymmy cede a los favores", pct(w.favor > 0, np.ones(n)), "%"),
            "estres_min_impago_pct": ("Préstamos sin devolver, en la prueba más favorable", low, "%"),
            "estres_max_impago_pct": ("Préstamos sin devolver, en la prueba más dura", high, "%"),
            "estres_min_perdida": ("Pérdida media en la prueba más favorable", a, "€"),
            "estres_max_perdida": ("Pérdida media en la prueba más dura", b, "€"),
            "estres_min_dia_critico": ("Día crítico más temprano en las pruebas", c, "días"),
            "estres_max_dia_critico": ("Día crítico más tardío en las pruebas", d, "días"),
            "estres_mismos_extremos": ("Pruebas de las ocho en que el mejor y el peor pagador no cambian", sum((ranking(x)[0], ranking(x)[3]) == (order[0], order[3]) for x in band.values()), "pruebas"),
            "estres_mismo_orden": ("Pruebas de las ocho en que el orden de los cuatro no cambia", sum(ranking(x) == order for x in band.values()), "pruebas"),
            "estres_pruebas": ("Pruebas de la banda", len(band), "pruebas"),
        }
        for k, i in enumerate(order, 1):
            name = NAMES[i]
            out |= {f"ranking_{k}_{to}": (f"Puesto {k}, {LABELS[i]}: {out[f'{name}_{of}'][0]}", *out[f"{name}_{of}"][1:]) for to, of in (
                ("cobro_total_de_1000", "dia365"), ("dias_silencio", "leido"), ("perdida_media_euros", "perdida"), ("ruptura_amistad_pct", "rota_pct"))}
    return out


def story(rule: str) -> list[dict]:
    """La partida que se ve de cerca, día a día: pagado, días en leído y amistad, por amigo."""
    pays, dated = STORY["fechas" if rule == "fechas" else "verbal"], rule == "fechas"
    paid, read, bond, since = [0] * 4, [0] * 4, [1.0] * 4, [None] * 4
    out = []
    for d in range(DAYS + 1):
        for day, i, euros in pays:
            if day == d:
                paid[i] += euros
                since[i] = None
                bond[i] = min(1.0, bond[i] + 0.08)
        if d in STORY_NOTES and not dated:
            for i in range(4):
                if paid[i] < 900:
                    since[i] = None if d in STORY_ANSWERS[i] else (since[i] if since[i] is not None else d)
        for i in range(4):
            read[i] = d - since[i] if since[i] is not None and paid[i] < 900 else 0
            if d > 60 and paid[i] < 900:
                bond[i] = max(0.0, bond[i] - (0.0008, 0.0036, 0.0030, 0.0042)[i])
        out.append({"kind": "dia", "d": d, "pagado": list(paid), "leido": list(read), "amistad": [round(100 * b) for b in bond]})
    return out


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    """La partida que se ve de cerca, que es la misma en todos los ensayos: no se sortea."""
    days = story("verbal")
    out = {k: v for k, v in STORY_FACTS.items()}
    out |= {f"{name}_paid": (f"Lo que ha devuelto {LABELS[i]} al acabar el año", days[-1]["pagado"][i], "€") for i, name in enumerate(NAMES)}
    out |= {f"{name}_left": (f"Lo que le queda por devolver a {LABELS[i]}", 900 - days[-1]["pagado"][i], "€") for i, name in enumerate(NAMES)}
    out["left_240"] = ("Lo que le deben a Jymmy el día 240", 3_600 - sum(days[240]["pagado"]), "€")
    out["alex_125"] = ("Lo que ha devuelto Alex el día 125", days[125]["pagado"][ALEX], "€")
    return out


def events(run: Run, trial: int) -> list[dict]:
    """Para la pantalla: la salida, los mil grupos y una línea por día de la partida."""
    w = run.log
    rule = "fechas" if w.p["three_dates"] else "verbal"
    bits = lambda mask: "".join("1" if x else "0" for x in mask)  # noqa: E731
    return [
        {"kind": "salida", "names": list(NAMES), "days": DAYS, "loan": int(w.p["loan"]), "term": w.term, "rule": rule, "bridge": STORY_BRIDGE},
        {"kind": "mil", "cobrado": [bits(w.full[:, i]) for i in range(4)], "rota": [bits(w.broken[:, i]) for i in range(4)], "hecho": [bits(w.granted[:, i]) for i in range(4)]},
        *story(rule),
    ]


def risk_table(p: dict, seed_u: np.ndarray) -> list[dict]:
    """Lo que enseña el simulador de la web: cada plazo e importe, con y sin las tres fechas."""
    rows = []
    for term in (30, 60, 90, 120):
        for loan in (150, 300, 600, 900):
            for dates in (0, 1):
                w = lend({**p, "term": term, "loan": loan, "three_dates": dates}, seed_u)
                rows.append({"term": term, "loan": loan, "dates": dates, "who": [
                    {"full": round(100 * float(w.full[:, i].sum() / w.granted[:, i].sum())), "lost": round(float(w.lost[:, i].sum() / w.granted[:, i].sum())),
                     "broken": round(100 * float(w.broken[:, i].mean())), "read": round(float(w.read[:, i].sum() / w.granted[:, i].sum())), "out": round(100 * float(1 - w.granted[:, i].mean()))} for i in range(4)]})
    return rows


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
