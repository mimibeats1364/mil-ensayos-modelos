"""Cinco amigos y un solo local: subasta de coste hundido, zancadillas y castigo costoso, día a día.

Don Emilio traspasa su local 12.000 € por debajo del mercado, pero solo firma con un titular y solo durante treinta días.
Cada día, en este orden:
 1. Rodrigo, Alex, Jymmy y, si ya se ha presentado, Rubén deciden. Quien va por detrás se plantea adelantar al primero:
    pagar lo que le separa y un poco más. Ese dinero no se devuelve (Shubik, 1971). Paga si
        w·(V − r) + w·k·S·(λ − 1)  >  (1 − w)·λ·r
    con V = el premio, r = lo que cuesta adelantar, w = 1 / rivales en pie, λ = la aversión a perder (Tversky y Kahneman)
    y S = lo que ya lleva enterrado, que pesa k. Con k = 0, el pasado no cuenta.
 2. Si no le compensa o no le llega el dinero, o lo acepta y se retira, o ataca al primero (Tullock, 1980; Lazear, 1989).
    No lo acepta con probabilidad 1 − (1 − orgullo)·exp(−k·λ·S/V): a más enterrado, peor perder. El ataque rompe su amistad
    con el primero, que responde con la misma moneda si le puede el orgullo.
 3. Rubén, el mediador, ve las carpetas de todos: mientras haya dos en la pelea puede presentarse a escondidas. Cuando se
    descubre, se rompen sus tres hilos con los rivales y Jymmy, si le puede el orgullo o lo enterrado, impugna.
 4. Cada impugnación abierta va rompiendo los hilos que quedan entre los rivales.
 5. Con bastantes hilos rotos, Nacho puede pagar de su bolsillo por vetar el trato (Güth et al., 1982; Fehr y Gächter, 2002).

Si se queda uno solo y no hay nada impugnado, firma ese día. Si no, el día 30 Don Emilio cuenta los líos: si pasan de su
paciencia, que en unos pocos mundos es infinita, se lo da a una franquicia. Si los aguanta, firma con el primero, que antes
tiene que devolver lo gastado a cada amigo que mantiene una impugnación. Hay ganador neto solo si, después de todo, le queda más dinero que el día 1.

Con el sobre cerrado (Knaster y Steinhaus, 1948), el día 1 cada uno escribe lo que vale el local para él; gana la cifra más
alta y paga cuatro quintas partes de ella, a partes iguales, a los otros cuatro. Si alguien se echa atrás, empieza la guerra.

Los importes, los ritmos y las probabilidades son los parámetros de este tablero, no medidas de amigos de verdad.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 202604
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [570]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "1c94ae688f8c4fe141d3829fccb86aeb9804c838993fb461d069dfd055e2196c"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "players", "label": "Amigos en la mesa", "value": 5, "unit": "amigos", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "days", "label": "Días de plazo", "value": 30, "unit": "días", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "prize", "label": "Ventaja del local frente al mercado", "value": 12000, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "loss_aversion", "label": "Cuánto más duele perder que gusta ganar", "value": 2.25, "unit": "veces", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "sunk_weight", "label": "Cuánto pesa lo ya gastado al decidir", "value": 1.0, "unit": "veces", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "pride", "label": "Probabilidad de no aceptar la derrota", "value": 0.7, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "pace", "label": "Probabilidad diaria de que a cada uno le toque decidir", "value": 0.4, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "margin", "label": "Cuánto se adelanta al primero cada vez", "value": 250, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "savings", "label": "Ahorros disponibles del amigo típico", "value": 5500, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "claim_cost", "label": "Lo que cuesta impugnar", "value": 200, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "temptation", "label": "Probabilidad diaria de que Rubén se presente a escondidas", "value": 0.06, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "notice", "label": "Probabilidad diaria de descubrirlo", "value": 0.5, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "contagion", "label": "Probabilidad diaria de que cada impugnación abierta rompa otro hilo", "value": 0.05, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "threshold", "label": "Hilos rotos a partir de los que Nacho se plantea vetar", "value": 4, "unit": "hilos", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "punishers", "label": "Parte de los mundos en que Nacho es de los que castigan", "value": 0.84, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "veto_cost", "label": "Lo que paga Nacho por vetar", "value": 350, "unit": "€", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "patience", "label": "Líos que aguanta Don Emilio", "value": 2, "unit": "líos", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "saints", "label": "Parte de los mundos en que Don Emilio tiene paciencia infinita", "value": 0.05, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "value_spread", "label": "Cuánto cambia el valor del local de un amigo a otro", "value": 0.2, "unit": "parte", "integer": False, "bounds": [0, 1], "stressed": True},
    {"parameter": "sealed", "label": "Sobre cerrado el día 1", "value": 0, "unit": "sí o no", "integer": True, "bounds": [0, 1], "stressed": False},
    {"parameter": "friction", "label": "Probabilidad de que alguien se eche atrás tras abrir los sobres", "value": 0, "unit": "probabilidad", "integer": False, "bounds": [0, 1], "stressed": False},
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
TURNS = (RODRIGO, ALEX, JYMMY, RUBEN)  # quién decide antes cada día: primero, quien tiene el dinero listo
LINKS = tuple(combinations(range(5), 2))
WEALTH = np.array([0.5, 1.0, 0.8, 1.5, 1.0])  # ahorros de cada uno respecto a los típicos: Alex va justo; Rodrigo, holgado
OPENING = 3.0  # el primer pago (informe, fianza y reserva) frente a lo que cuesta después cada mejora
VETO_WEIGHT = 2  # líos que suma un veto formal; todo lo demás suma uno
ONCE, TWIST = 14, 6  # números al azar: por mundo y, cada día, por amigo

PARAMETERS = (
    "players", "days", "prize", "loss_aversion", "sunk_weight", "pride", "pace", "margin", "savings", "claim_cost",
    "temptation", "notice", "contagion", "threshold", "punishers", "veto_cost", "patience", "saints", "value_spread", "sealed", "friction",
)
OUTCOMES = (("nadie", "Nadie sale ganando", "breaks"), ("alguien", "Alguien sale ganando", "cooperates"))
METRIC = ("Dinero quemado entre los cinco amigos", "€")
CLAIM = ("Sin una regla previa, en la gran mayoría de los mundos nadie sale ganando", "nadie", (80, 100))
COUNTRY = None
VARIANTS = (
    ("sobre", "Sobre cerrado el día 1", {"sealed": 1}),
    ("sobre_friccion", "Sobre cerrado, y a veces alguien se echa atrás", {"sealed": 1, "friction": 0.05}),
)
GRID = 11  # casillas por lado del mapa de fases


def draws(p: dict) -> int:
    return ONCE + p["days"] * 5 * TWIST


def play(p: dict, u: np.ndarray) -> SimpleNamespace:
    n, days, prize = len(u), p["days"], p["prize"]
    once, daily = u[:, :ONCE], u[:, ONCE:].reshape(n, days, 5, TWIST)
    rows = np.arange(n)
    value = prize * (1 + p["value_spread"] * (2 * once[:, :5] - 1))
    savings = p["savings"] * WEALTH * (0.75 + 0.5 * once[:, 5:10])
    patience = np.where(once[:, 13] < p["saints"], np.inf, p["patience"] * (0.5 + once[:, 10]))
    punisher = once[:, 11] < p["punishers"]
    agreed = (p["sealed"] == 1) & (once[:, 12] >= p["friction"])

    folder = np.zeros((n, 5))  # lo pagado por ir primero
    burned = np.zeros((n, 5))  # todo lo quemado, con impugnaciones y veto
    active = np.tile([True, True, False, True, False], (n, 1))
    claim = np.zeros((n, 5), bool)
    alive = np.ones((n, 5, 5), bool) & ~np.eye(5, dtype=bool)
    trouble = np.zeros(n)
    registered, revealed, vetoed, signed = (np.full(n, -1) for _ in range(4))
    playing = ~agreed
    history = {k: np.zeros((n, days, *s), t) for k, s, t in (
        ("burned", (5,), float), ("alive", (5, 5), bool), ("active", (5,), bool), ("trouble", (), float))}
    log = [[] for _ in range(n)]

    def cut(who: np.ndarray, a, b) -> np.ndarray:
        """Rompe el hilo entre a y b en esos mundos, y dice en cuáles seguía entero."""
        was = alive[who, a, b]
        alive[who, a, b] = alive[who, b, a] = False
        return was

    def note(where: np.ndarray, day: int, kind: str, **more) -> None:
        for k, trial in enumerate(np.flatnonzero(where) if where.dtype == bool else where):
            log[trial].append({"day": day + 1, "kind": kind, **{key: (v[k].item() if isinstance(v, np.ndarray) else v) for key, v in more.items()}})

    def protest(who: np.ndarray, i, day: int) -> None:
        """Presentar una impugnación: cuesta dinero y es un lío más para Don Emilio."""
        burned[who, i] += p["claim_cost"]
        claim[who, i] = True
        trouble[who] += 1

    for day in range(days):
        for i in TURNS:
            dice = daily[:, day, i]
            rivals = active.sum(1)
            lead = folder.max(1)
            first = np.where(lead > 0, folder.argmax(1), -1)
            s = folder[:, i]
            new = s == 0
            r = np.where(new & (lead == 0), OPENING * p["margin"] * (0.7 + 0.6 * dice[:, 1]), lead - s + p["margin"] * (0.4 + 1.2 * dice[:, 1]))
            r = 10 * np.round(r / 10)
            w = 1 / np.maximum(rivals, 1)
            trapped = p["sunk_weight"] * s
            worth = w * (prize - r) + w * trapped * (p["loss_aversion"] - 1) > (1 - w) * p["loss_aversion"] * r
            turn = playing & active[:, i] & (first != i) & (dice[:, 0] < p["pace"])
            pays = turn & worth & (burned[:, i] + r <= savings[:, i])
            folder[pays, i] += r[pays]
            burned[pays, i] += r[pays]
            note(pays, day, "puja", who=i, euros=r[pays])

            stuck = turn & ~pays & (first >= 0)
            grudge = 1 - (1 - p["pride"]) * np.exp(-p["loss_aversion"] * trapped / prize)
            fights = stuck & (dice[:, 2] < grudge)
            quits = stuck & ~fights
            active[quits, i] = False
            note(quits, day, "retirada", who=i)
            w1 = np.flatnonzero(fights)
            protest(w1, i, day)
            broke = cut(w1, i, first[w1])
            note(w1, day, "ataque", who=i, to=first[w1], broke=broke)
            w2 = np.flatnonzero(fights & (dice[:, 3] < p["pride"]))
            protest(w2, first[w2], day)
            note(w2, day, "respuesta", who=first[w2], to=i)

        mediator, guardian = daily[:, day, RUBEN], daily[:, day, NACHO]
        fighting = (active & (folder > 0))[:, [ALEX, JYMMY, RODRIGO]].sum(1) >= 2
        hidden = playing & (registered >= 0) & (revealed < 0)
        found = np.flatnonzero(hidden & (mediator[:, 4] < p["notice"]))
        for other in (ALEX, JYMMY, RODRIGO):
            cut(found, RUBEN, other)
        bitter = 1 - (1 - p["pride"]) * np.exp(-p["loss_aversion"] * p["sunk_weight"] * folder[found, JYMMY] / prize)
        protest(found[mediator[found, 2] < bitter], JYMMY, day)
        revealed[found] = day + 1
        note(found, day, "descubierto", who=JYMMY, to=RUBEN)
        enters = playing & (registered < 0) & fighting & (mediator[:, 5] < p["temptation"])
        fee = 10 * np.round(OPENING * p["margin"] * (0.7 + 0.6 * mediator[:, 1]) / 10)
        folder[enters, RUBEN] += fee[enters]
        burned[enters, RUBEN] += fee[enters]
        active[enters, RUBEN] = True
        registered[enters] = day + 1
        note(enters, day, "registro", who=RUBEN, euros=fee[enters])

        heat = p["contagion"] * claim.sum(1)
        for k, (a, b) in enumerate(combinations((ALEX, JYMMY, RUBEN, RODRIGO), 2)):
            spark = daily[:, day, NACHO, 0] if k == 0 else daily[:, day, (k - 1) % 5, 3 + (k - 1) // 5]
            who = np.flatnonzero(playing & alive[:, a, b] & (spark < heat) & ((registered < 0) | (revealed >= 0) | (RUBEN not in (a, b))))
            cut(who, a, b)
            note(who, day, "enfriamiento", who=a, to=b)

        broken = 10 - alive.sum((1, 2)) // 2
        veto = np.flatnonzero(playing & punisher & (vetoed < 0) & (broken >= p["threshold"]) & (guardian[:, 2] < p["pride"] / 4))
        burned[veto, NACHO] += p["veto_cost"]
        vetoed[veto] = day + 1
        trouble[veto] += VETO_WEIGHT
        for other in range(4):  # rompe con quien ya ha roto con alguien más
            cut(veto[(~alive[veto, other]).sum(1) > 1], NACHO, other)
        note(veto, day, "veto", who=NACHO, euros=float(p["veto_cost"]))

        alone = playing & (active.sum(1) == 1) & ~claim.any(1) & (vetoed < 0) & (folder.max(1) > 0)
        signed[alone] = day + 1
        note(alone, day, "firma", who=folder.argmax(1)[alone])
        playing = playing & ~alone
        for key, now in (("burned", burned), ("alive", alive), ("active", active), ("trouble", trouble)):
            history[key][:, day] = now

    winner = folder.argmax(1)
    own = burned[rows, winner]
    owed = np.where(signed >= 0, 0.0, (burned * claim).sum(1) - np.where(claim[rows, winner], own, 0))
    patient = (signed >= 0) | (trouble <= patience)
    gets = ~agreed & patient & (owed <= prize) & (folder.max(1) > 0)
    net = -burned
    net[gets, winner[gets]] += prize - owed[gets]
    back = gets[:, None] & (signed < 0)[:, None] & claim & (np.arange(5) != winner[:, None])
    net[back] = 0.0

    top = value.argmax(1)
    share = value.max(1) / 5
    settled_net = np.where(np.arange(5) == top[:, None], prize - 4 * share[:, None], share[:, None])
    net = np.where(agreed[:, None], settled_net, net)
    return SimpleNamespace(
        p=p, value=value, burned=burned, folder=folder, alive=alive, claim=claim, trouble=trouble, registered=registered, revealed=revealed,
        vetoed=vetoed, signed=signed, agreed=agreed, winner=np.where(agreed, top, winner), owed=owed, gets=gets, net=net, share=share,
        history=history, log=log, live=alive.sum((1, 2)) // 2, total=burned.sum(1),
    )


def run(p: dict, u: np.ndarray) -> Run:
    if p["players"] != len(NAMES):
        raise SystemExit(f"Este tablero es de {len(NAMES)} amigos")
    g = play(p, u)
    g.u = u
    outcome = (g.net > 0).any(1).astype(int)
    settled = np.where(g.agreed, 1, np.where(g.signed >= 0, g.signed, p["days"]))
    return Run(outcome=outcome, metric=g.total, settled=settled, steps=p["days"], log=g)


def pyrrhic(g: SimpleNamespace) -> np.ndarray:
    """Se lleva la llave y acaba con menos dinero que el día 1."""
    return g.gets & (g.net.max(1) <= 0)


def phase_map(g: SimpleNamespace) -> np.ndarray:
    """% de mundos sin ganador neto, con el orgullo (filas) y el peso del coste hundido (columnas) de 0 al doble."""
    def cell(pride: float, sunk: float) -> float:
        q = play({**g.p, "pride": pride, "sunk_weight": sunk}, g.u)
        return 100 * float((q.net.max(1) <= 0).mean())
    scale = np.linspace(0, 2, GRID)
    return np.array([[cell(min(1.0, a * g.p["pride"]), b * g.p["sunk_weight"]) for b in scale] for a in scale])


def facts(run: Run, base: Run) -> dict:
    g = run.log
    n = lambda mask: int(np.sum(mask))  # noqa: E731
    withdrawn = ~g.agreed & ~g.gets
    out = {
        "players": ("Amigos en la mesa", g.p["players"], "amigos"),
        "days": ("Días de plazo", g.p["days"], "días"),
        "prize": ("Ventaja del local frente al mercado", g.p["prize"], "€"),
        "titular": ("Titulares que admite el contrato", 1, "titular"),
        "others": ("Amigos que no se quedan el local", g.p["players"] - 1, "amigos"),
        "links": ("Hilos de amistad entre los cinco", len(LINKS), "hilos"),
        "veto_cost": ("Lo que paga Nacho por vetar el trato", g.p["veto_cost"], "€"),
        "nobody": ("Mundos sin ningún ganador neto", n(g.net.max(1) <= 0), "mundos"),
        "somebody": ("Mundos con algún ganador neto", n(g.net.max(1) > 0), "mundos"),
        "withdrawn": ("Mundos en que el local acaba en la franquicia", n(withdrawn), "mundos"),
        "pyrrhic": ("Mundos con victoria pírrica", n(pyrrhic(g)), "mundos"),
        "friendship": ("Mundos en que se rompe más de la mitad de los hilos", n(g.live < 5), "mundos"),
        "all_broken": ("Mundos sin un solo hilo entero", n(g.live == 0), "mundos"),
        "burned_median": ("Dinero quemado entre los cinco, en el mundo del centro", int(np.median(g.total)), "€"),
        "broken_median": ("Hilos rotos en el mundo del centro", int(np.median(10 - g.live)), "hilos"),
        "mediator": ("Mundos en que Rubén se presenta a escondidas", n(g.registered >= 0), "mundos"),
        "vetoes": ("Mundos en que Nacho veta el trato", n(g.vetoed >= 0), "mundos"),
        "five_win": ("Mundos en que los cinco acaban con más dinero", n((g.net > 0).all(1)), "mundos"),
        "five_win_whole": ("Mundos en que los cinco ganan y no se rompe ningún hilo", n((g.net > 0).all(1) & (g.live == 10)), "mundos"),
        "share_median": ("Compensación de cada amigo con el sobre, en el mundo del centro", int(np.round(np.median(g.share))), "€"),
    }
    # el primer día en que se rompen tres hilos o más de golpe: ¿de quién sale?
    before = np.concatenate([np.full((len(g.live), 1), 10), g.history["alive"].sum((2, 3)) // 2], 1)
    burst = before[:, :-1] - before[:, 1:] >= 3
    first = np.where(burst.any(1), burst.argmax(1) + 1, -1)
    out["burst"] = ("Mundos en que se rompen tres hilos o más en un solo día", n(first > 0), "mundos")
    out["spark_ruben"] = ("Mundos en que esa primera rotura en cadena es descubrir a Rubén", n((first > 0) & (first == g.revealed)), "mundos")
    if run is base:
        grid = phase_map(g)
        out["map_cells"] = ("Casillas del mapa de orgullo y coste hundido", grid.size, "casillas")
        out["map_red"] = ("Casillas en que lo normal es que nadie gane", int((grid > 50).sum()), "casillas")
        out["map_red_pct"] = ("Parte del mapa en que lo normal es que nadie gane", int(100 * (grid > 50).mean()), "%")
        out |= {f"map_{a}_{b}": (f"Sin ganador neto con orgullo {a} y coste hundido {b}", round(float(grid[a, b]), 1), "%") for a in range(GRID) for b in range(GRID)}
    return out


def rank(run: Run, trial: int) -> int:
    """Puesto del mundo al ordenarlos de menos a más dinero quemado."""
    return int(np.flatnonzero(np.lexsort((np.arange(len(run.metric)), run.metric)) == trial)[0]) + 1


def trial_facts(run: Run, trial: int, base: Run) -> dict:
    g, t = run.log, trial
    out = {
        "rank": ("Puesto del mundo, de menos a más dinero quemado", rank(base, t), "puesto"),
        "burned": ("Dinero quemado entre los cinco", int(g.total[t]), "€"),
        "live": ("Hilos de amistad enteros al final", int(g.live[t]), "hilos"),
        "broken": ("Hilos de amistad rotos al final", 10 - int(g.live[t]), "hilos"),
        "winners": ("Ganadores netos", int((g.net[t] > 0).sum()), "ganadores"),
        "share": ("Compensación de cada amigo con el sobre", int(round(g.share[t])), "€"),
        "revealed": ("Día en que se descubre a Rubén", int(g.revealed[t]), "día"),
        "registered": ("Día en que se presenta Rubén", int(g.registered[t]), "día"),
        "vetoed": ("Día en que Nacho veta el trato", int(g.vetoed[t]), "día"),
        "secret": ("Días que Rubén lo guarda en secreto", int(g.revealed[t] - g.registered[t]), "días"),
        "protesters": ("Amigos con una impugnación abierta al final", int(g.claim[t].sum()), "amigos"),
        "troubles": ("Líos que le llegan a Don Emilio", int(g.trouble[t]), "líos"),
    }
    for i, name in enumerate(NAMES):
        out[f"{name}_burned"] = (f"Quemado por {name.capitalize()}", int(g.burned[t, i]), "€")
        out[f"{name}_net"] = (f"Saldo de {name.capitalize()}", int(round(g.net[t, i])), "€")
    paid = [e for e in g.log[t] if e["kind"] in ("puja", "registro")]
    for i, name in enumerate(NAMES[:4]):
        own = [e for e in paid if e["who"] == i]
        if own:
            out[f"{name}_first"] = (f"Primer pago de {name.capitalize()}", int(own[0]["euros"]), "€")
            out[f"{name}_first_day"] = (f"Día del primer pago de {name.capitalize()}", own[0]["day"], "día")
    if "alex_first" in out and "rodrigo_first" in out:
        out["alex_over"] = ("Lo que Alex adelanta a Rodrigo con su primer pago", out["alex_first"][1] - out["rodrigo_first"][1], "€")
    for day in range(1, g.p["days"] + 1):
        out[f"burned_{day}"] = (f"Quemado entre los cinco hasta el día {day}", int(g.history["burned"][t, day - 1].sum()), "€")
        out[f"alex_{day}"] = (f"Quemado por Alex hasta el día {day}", int(g.history["burned"][t, day - 1, ALEX]), "€")
        out[f"live_{day}"] = (f"Hilos enteros al acabar el día {day}", int(g.history["alive"][t, day - 1].sum() // 2), "hilos")
    return out


def events(run: Run, trial: int) -> list[dict]:
    g, t = run.log, trial
    lines = [{"kind": "tablero", "names": list(NAMES), "days": g.p["days"], "prize": g.p["prize"], "agreed": bool(g.agreed[t]),
              "value": [round(float(v)) for v in g.value[t]], "winner": int(g.winner[t]), "share": round(float(g.share[t])),
              "net": [round(float(v)) for v in g.net[t]], "gets": bool(g.gets[t])}]
    for day in range(g.p["days"]):
        lines.append({"kind": "dia", "day": day + 1, "burned": [int(v) for v in g.history["burned"][t, day]],
                      "live": [f"{a}{b}" for a, b in LINKS if g.history["alive"][t, day, a, b]],
                      "active": [bool(v) for v in g.history["active"][t, day]], "trouble": int(g.history["trouble"][t, day]),
                      "events": [e for e in g.log[t] if e["day"] == day + 1]})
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
