"""Red de tratos con garantía: ¿se puede vivir donde nadie se fía de nadie?

Veinticuatro fichas en una mesa, unidas por hilos con sus vecinas. En cada paso, un hilo al azar se convierte en trato:

1. El trato se cumple si ninguna de las dos fichas lo rompe.
2. Un trato cumplido puede convencer a quien observa. Uno roto le quita un grado de confianza a quien lo sufre.
3. A veces alguien responde, y quien rompió vuelve a observar.

La regla que cambia es la tercera. Con garantía plena, alguien responde siempre, gratis y sin equivocarse: es el caso ideal, y sirve de
techo. Una garantía de verdad responde menos veces, y tiene dos defectos:

- Reclamar desgasta. A veces, a quien reclama le cuesta otro grado de confianza, aunque le den la razón.
- Se equivoca. A veces la respuesta cae en quien no era: esa persona pierde otro grado y quien rompió sigue igual.

Sin la regla, las mesas son las mismas que en la red de tratos de siempre: los dos defectos gastan números aparte, al final de cada
secuencia.

Quien pierde toda la confianza deja de cumplir, aunque nunca engañara a nadie: se ha cerrado. Para quien trata con esa persona cuenta lo
mismo que un engaño, y así se contagia. Por eso se distingue a quien rompía tratos al empezar de quien ha acabado cerrándose.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20270112
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [768, 189, 861]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "0bd4964cd74dcf5b64ea2dc12513cbf7e17aee18239c0f7a876d7bde9a999093"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "initial_trust", "label": "Confianza al empezar", "value": 41.0, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "initial_cheaters", "label": "Rompen desde el principio", "value": 15, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "response", "label": "Alguien responde", "value": 30, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "persuasion", "label": "Un trato cumplido convence", "value": 30, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "deals", "label": "Tratos por mesa", "value": 240, "unit": "tratos", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "friction", "label": "Reclamar desgasta", "value": 0, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": False},
    {"parameter": "errors", "label": "Respuestas que caen en quien no era", "value": 0, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": False},
]
COUNTRIES = [
    {"id": "S2.d1", "country": "ES", "value": 41.0},  # Our World in Data, 2024
    {"id": "S2.d2", "country": "MX", "value": 10.5},  # Our World in Data, 2024
    {"id": "S2.d3", "country": "PE", "value": 4.2},  # Our World in Data, 2024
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

from fractions import Fraction



PARAMETERS = ("initial_trust", "initial_cheaters", "response", "persuasion", "deals", "friction", "errors")
OUTCOMES = (
    ("trust_holds", "La confianza aguanta", "cooperates"),
    ("undecided", "Nadie se decide", "observes"),
    ("cheating_rules", "Manda quien rompe", "breaks"),
)
METRIC = ("Tratos cumplidos", "%")
CLAIM = ("La confianza aguanta en más de la mitad de las mesas", "trust_holds", (50, 100))
COUNTRY = ("initial_trust", "trust_most_people")
REAL = {"response": 50, "friction": 20, "errors": 10}  # una garantía con sus defectos
VARIANTS = (
    ("nobody", "No responde nadie", {"response": 0}),
    ("guarantee", "Siempre responde alguien", {"response": 100}),
    ("real", "Responde la mitad de las veces, y a veces mal", REAL),
)
ALONE = ("nobody",)  # se enseña sola: ninguna mesa es corriente a la vez sin respuesta y con ella
TAKEOFF = 0.9  # la confianza ha despegado si aguanta en nueve de cada diez mesas
HARDER = 2  # por cuánto se multiplican los dos defectos en la prueba más dura

ROLES = ("cooperates", "observes", "breaks")  # el orden importa: perder confianza es avanzar un puesto
COOPERATES, OBSERVES, BREAKS = range(3)
COLS, ROWS = 6, 4
TOKENS = COLS * ROWS
THREADS = np.array(
    [(r * COLS + c, r * COLS + c + 1) for r in range(ROWS) for c in range(COLS - 1)]
    + [(r * COLS + c, (r + 1) * COLS + c) for r in range(ROWS - 1) for c in range(COLS)]
)


def draws(p: dict) -> int:
    return TOKENS + 6 * int(p["deals"])


def classify(roles: np.ndarray) -> np.ndarray:
    """Manda quien pasa de la mitad de la mesa; si nadie llega, no se decide."""
    majority = lambda role: (roles == role).sum(axis=-1) * 2 > TOKENS  # noqa: E731
    return np.where(majority(COOPERATES), 0, np.where(majority(BREAKS), 2, 1))


def seat(p: dict, u: np.ndarray, lone: bool = False) -> np.ndarray:
    """El papel de cada ficha al empezar. `lone`: un solo tramposo por mesa, quien más cerca estaba de serlo; los demás, honestos."""
    start = u[:, :TOKENS]
    roles = np.where(start < p["initial_trust"] / 100, COOPERATES, OBSERVES)
    if lone:
        roles[np.arange(len(u)), start.argmax(axis=1)] = BREAKS
    else:
        roles[start >= 1 - p["initial_cheaters"] / 100] = BREAKS
    return roles


def play(p: dict, u: np.ndarray, lone: bool = False) -> dict:
    """Los tratos, uno a uno, en todas las mesas a la vez: el papel de cada ficha antes y después de cada uno, y qué pasó."""
    trials, steps = len(u), int(p["deals"])
    row = np.arange(trials)
    chance = u[:, TOKENS : TOKENS + 4 * steps].reshape(trials, steps, 4)
    flaw = u[:, TOKENS + 4 * steps :].reshape(trials, steps, 2)
    roles = seat(p, u, lone)

    thread = (chance[..., 0] * len(THREADS)).astype(int)
    history = np.zeros((trials, steps + 1, TOKENS), dtype=np.int8)
    history[:, 0] = roles
    kept, answered, wrong = np.zeros((3, trials, steps), dtype=bool)
    for t in range(steps):
        ends = THREADS[thread[:, t]]
        before = roles[row[:, None], ends]
        ok = (before != BREAKS).all(axis=1)
        reply = ~ok & (chance[:, t, 1] < p["response"] / 100)
        miss = reply & (flaw[:, t, 0] < p["errors"] / 100)
        worn = reply & (flaw[:, t, 1] < p["friction"] / 100)
        now = before.copy()
        now[ok[:, None] & (before == OBSERVES) & (chance[:, t, 2:] < p["persuasion"] / 100)] = COOPERATES
        cheated = ~ok[:, None] & (before != BREAKS)
        now[cheated] += 1
        hurt = cheated & (miss | worn)[:, None]
        now[hurt] = np.minimum(now[hurt] + 1, BREAKS)
        now[(reply & ~miss)[:, None] & (before == BREAKS)] = OBSERVES
        roles[row[:, None], ends] = now
        history[:, t + 1] = roles
        kept[:, t], answered[:, t], wrong[:, t] = ok, reply & ~miss, miss
    return {"thread": thread, "history": history, "kept": kept, "answered": answered, "wrong": wrong}


def run(p: dict, u: np.ndarray) -> Run:
    log = play(p, u)
    outcome = classify(log["history"])
    return Run(outcome[:, -1], 100 * log["kept"].mean(axis=1), settled_step(outcome), int(p["deals"]), {**log, "p": p, "u": u})


def holding(p: dict, u: np.ndarray, lone: bool = False) -> float:
    """En qué parte de las mesas aguanta la confianza."""
    return (classify(play(p, u, lone)["history"][:, -1]) == 0).mean()


def takeoff(p: dict, u: np.ndarray) -> int | None:
    """Cada cuántas veces de cien hay que responder, como poco, para que la confianza despegue. Se busca por mitades: con más respuestas nunca va peor. None si no despega ni respondiendo siempre."""
    low, high = 0, 101
    while low < high:
        level = (low + high) // 2
        if holding({**p, "response": level}, u) >= TAKEOFF:
            high = level
        else:
            low = level + 1
    return high if high <= 100 else None


# las curvas que enseña el vídeo: en cuántas mesas aguanta la confianza según cada cuánto se responde
CURVES = {"ideal": {}, "real": REAL, "double": {**REAL, **{k: HARDER * v for k, v in REAL.items() if k != "response"}}}


def curve(p: dict, u: np.ndarray, levels: range = range(0, 101)) -> list[int]:
    return [round(len(u) * holding({**p, "response": level}, u)) for level in levels]


def _number(value: float) -> float | int:
    value = round(float(value), 1)
    return int(value) if value == int(value) else value


def facts(run: Run, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo que el guion puede contar de mil mesas. `base` es la corrida sin cambios."""
    log, p, u = run.log, run.log["p"], run.log["u"]
    start, end = log["history"][:, 0] == BREAKS, log["history"][:, -1] == BREAKS
    lost = run.outcome != 0
    of_lost = lambda who: _number(who[lost].sum(axis=1).mean()) if lost.any() else 0  # noqa: E731
    told = {
        "cheaters_start": ("Fichas que rompen tratos desde el principio, de media por mesa", _number(start.sum(axis=1).mean()), "fichas"),
        "lost_closed": ("En las mesas que no aguantan, fichas que acaban sin cumplir, de media", of_lost(end), "fichas"),
        "lost_cheaters": ("De esas, las que ya rompían tratos al empezar", of_lost(end & start), "fichas"),
        "lost_turned": ("Y las que empezaron cumpliendo y se han cerrado", of_lost(end & ~start), "fichas"),
        "typical_kept": ("Tratos que se cumplen en una mesa corriente", _number(np.median(run.metric)), "%"),
        "answered": ("Tratos rotos en que alguien responde a quien rompió, de media por mesa", _number(log["answered"].sum(axis=1).mean()), "tratos"),
        "wrong": ("Respuestas que caen en quien no era, de media por mesa", _number(log["wrong"].sum(axis=1).mean()), "respuestas"),
        "breaks_end": ("Fichas que acaban rompiendo tratos, de media por mesa", _number((log["history"][:, -1] == BREAKS).sum(axis=1).mean()), "fichas"),
    }
    if p["response"] != base.log["p"]["response"]:
        return told  # con la regla ya cambiada no hay umbral que buscar
    silent = {**p, "response": 0}
    told["nobody_answers"] = ("Mesas en que la confianza aguanta si no responde nunca nadie", _number(1000 * holding(silent, u)), "mesas")
    told["lone_cheater"] = ("Las mismas mesas con un solo tramposo en cada una, si no responde nunca nadie: en cuántas aguanta", _number(1000 * holding(silent, u, lone=True)), "mesas")
    levels = {
        "takeoff": ("Cada cuántas veces de cien hay que responder, gratis y sin fallos, para que la confianza aguante en nueve de cada diez mesas", takeoff(p, u), "%"),
        "takeoff_real": ("Lo mismo, si reclamar desgasta y a veces se responde a quien no era", takeoff({**p, **CURVES["real"]}, u), "%"),
        # los dos defectos son supuestos: así se ve cuánto depende el umbral de haberlos puesto en su sitio
        "takeoff_double": ("Lo mismo, con el doble de los dos defectos", takeoff({**p, **CURVES["double"]}, u), "%"),
    }
    told |= {key: level for key, level in levels.items() if level[1] is not None}
    return told | in_words(told)


def in_words(told: dict) -> dict[str, tuple[str, float, str]]:
    """Las mismas cifras, como se dicen al hablar: «nueve de cada diez», «una de cada cinco». Y las que son del diseño, no de la suerte."""
    share, defects = Fraction(TAKEOFF).limit_denominator(10), [k for k in REAL if k != "response"]
    said = {
        "people": ("Fichas en cada mesa", TOKENS, "fichas"),
        "deal_people": ("Fichas que se cruzan en cada trato", THREADS.shape[1], "fichas"),
        "lone": ("Tramposos en la prueba de uno solo", 1, "tramposo"),
        "defects": ("Defectos de la garantía de verdad", len(defects), "defectos"),
        "harder": ("Por cuánto se multiplican esos defectos en la prueba más dura", HARDER, "veces"),
        "takeoff_share": ("Mesas que tienen que aguantar para decir que la confianza ha despegado", share.numerator, f"de cada {share.denominator}"),
        "takeoff_of": ("De cada cuántas", share.denominator, "mesas"),
        "friction_in": ("Una de cada cuántas respuestas le sale cara a quien reclama", _number(100 / REAL["friction"]), "respuestas"),
        "errors_in": ("Una de cada cuántas respuestas cae en quien no era", _number(100 / REAL["errors"]), "respuestas"),
    }
    if "takeoff_double" in told:
        rough = Fraction(told["takeoff_double"][1], 100).limit_denominator(3)
        said["double_share"] = ("El umbral con el doble de defectos, redondeado", rough.numerator, f"de cada {rough.denominator}")
        said["double_of"] = ("De cada cuántas", rough.denominator, "veces")
    return said


def trial_facts(run: Run, trial: int, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo mismo, de una sola mesa. `percentile` y `tail` dicen si es corriente: con ellos, el vídeo no puede hacer pasar por normal una rara."""
    log, metric = run.log, run.metric
    first, end = log["history"][trial, 0], log["history"][trial, -1]
    worse, same = (metric < metric[trial]).mean(), (metric == metric[trial]).mean()
    place = 100 * (worse + same / 2)
    tail = 1000 * min(worse + same, 1 - worse)
    gap = np.abs(metric - base.metric)
    apart = {} if run is base else {"apart": ("Mesas que se separan de la suya de siempre tanto o más que esta", int(round(1000 * (gap >= gap[trial] - 1e-9).mean())), "mesas")}
    return apart | {
        "percentile": ("Puesto de esta mesa entre las mil, de la peor a la mejor", _number(place), "%"),
        "tail": ("Mesas que acaban como esta o todavía más lejos de la mediana", int(round(tail)), "mesas"),
        "cooperates_end": ("Fichas que acaban cooperando en esta mesa", int((end == COOPERATES).sum()), "fichas"),
        "breaks_end": ("Fichas que acaban rompiendo tratos en esta mesa", int((end == BREAKS).sum()), "fichas"),
        "cheaters_start": ("Fichas que rompen tratos desde el principio en esta mesa", int((first == BREAKS).sum()), "fichas"),
        "kept": ("Tratos que se cumplen en esta mesa", int(log["kept"][trial].sum()), "tratos"),
        "answered": ("Tratos rotos de esta mesa en que alguien responde a quien rompió", int(log["answered"][trial].sum()), "tratos"),
        "wrong": ("Respuestas de esta mesa que caen en quien no era", int(log["wrong"][trial].sum()), "respuestas"),
    }


def table() -> list[tuple[float, float]]:
    """Sitio de cada ficha en la mesa, de 0 a 1. El desorden es fijo: solo evita que parezca un tablero."""
    spots = []
    for k in range(TOKENS):
        c, r = k % COLS, k // COLS
        dx, dy = (k * 0.618 % 1 - 0.5) * 0.36, (k * 0.414 % 1 - 0.5) * 0.36
        spots.append((round((c + 0.5 + dx) / COLS, 4), round((r + 0.5 + dy) / ROWS, 4)))
    return spots


def events(run: Run, trial: int) -> list[dict]:
    """La mesa y una línea por trato. Si la respuesta cae en quien no era, el trato queda como roto: a quien rompió no le ha pasado nada."""
    log, history = run.log, run.log["history"][trial]
    lines = [
        {
            "kind": "start",
            "tokens": [{"x": x, "y": y, "role": ROLES[r]} for (x, y), r in zip(table(), history[0])],
            "threads": THREADS.tolist(),
        }
    ]
    for t in range(run.steps):
        changed = np.flatnonzero(history[t] != history[t + 1]).tolist()
        result = "kept" if log["kept"][trial, t] else "answered" if log["answered"][trial, t] else "broken"
        lines.append({"kind": "deal", "step": t + 1, "thread": int(log["thread"][trial, t]), "result": result, "roles": [[i, ROLES[history[t + 1, i]]] for i in changed]})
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
