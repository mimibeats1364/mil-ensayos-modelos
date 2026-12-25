"""Talento y suerte: todos empiezan con lo mismo. ¿Quién acaba rico?

Parte del modelo de Pluchino, Biondo y Rapisarda (2018), con otra mesa y otra pregunta: veinte personas en vez de mil,
sucesos independientes en vez de puntos que se pasean por un mapa, y como medida, el puesto en talento de quien acaba con
más dinero. Al empezar solo hay tres reglas:

1. Todo el mundo empieza con el mismo dinero.
2. A veces pasa una oportunidad. Quien la aprovecha dobla lo que tiene; el talento es cada cuánto se aprovecha.
3. A veces cae un revés. Deja con la mitad, sea quien sea.

El reloj va de medio en medio año. Si dos personas empatan en cabeza, se sortea.
"""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEED = 2018
TRIALS = 1000
STRESS = 0.2  # la prueba de estrés mueve cada supuesto un 20 % abajo y arriba
CHOSEN = [663]  # ensayos que el vídeo enseña de cerca porque los eligió su autor
PUBLISHED = "909463f24ecb2324c54b07b1eb3028e2379d08feeb676aa360e017b96da5a1f2"  # huella de los resultados del vídeo

ASSUMPTIONS = [
    {"parameter": "people", "label": "Personas en la mesa", "value": 20, "unit": "personas", "integer": True, "bounds": None, "stressed": True},
    {"parameter": "years", "label": "Años que dura una vida laboral", "value": 40, "unit": "años", "integer": True, "bounds": None, "stressed": False},
    {"parameter": "start", "label": "Dinero al empezar", "value": 10000, "unit": "€", "integer": False, "bounds": None, "stressed": False},
    {"parameter": "events", "label": "Sucesos en una vida", "value": 3.1, "unit": "sucesos", "integer": False, "bounds": [0, 80], "stressed": True},
    {"parameter": "good_events", "label": "Sucesos que son oportunidades", "value": 50, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "talent", "label": "Oportunidades que se aprovechan", "value": 60, "unit": "%", "integer": False, "bounds": [0, 100], "stressed": True},
    {"parameter": "talent_spread", "label": "Diferencias de talento", "value": 10, "unit": "puntos", "integer": False, "bounds": [0, 50], "stressed": True},
    {"parameter": "factor", "label": "Cuánto mueve cada golpe", "value": 2, "unit": "veces", "integer": False, "bounds": None, "stressed": True},
    {"parameter": "richest_tenth", "label": "Lo que tiene al empezar el 10 % más rico", "value": 10, "unit": "%", "integer": False, "bounds": [10, 100], "stressed": False},
    {"parameter": "net", "label": "Red: dinero del que nadie baja", "value": 0, "unit": "€", "integer": False, "bounds": None, "stressed": False},
]
COUNTRIES = [
    {"id": "S2.d1", "country": "ES", "value": 52.9},  # Banco de España, 2026
    {"id": "S3.d4", "country": "MX", "value": 49.4},  # Instituto Nacional de Estadística y Geografía, 2026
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

PARAMETERS = ("people", "years", "start", "events", "good_events", "talent", "talent_spread", "factor", "richest_tenth", "net")
OUTCOMES = (
    ("other_wins", "Gana otra persona", "observes"),
    ("talent_wins", "Gana un talento", "cooperates"),  # una de las que forman el cuarto de la mesa con más talento
)
METRIC = ("Cuántas tenían más talento que quien ganó", "personas")
CLAIM = ("En más de la mitad de las mesas no gana un talento", "other_wins", (50, 100))
REFERENCE = ("solo suerte", "luck_column")  # la altura que tendría cada columna del histograma si el talento no contara
COUNTRY = ("richest_tenth", "net_wealth_top10_share")
COUNTRY_FACT = "started_top"  # lo que enseña el gráfico de países
COMPARISON = ("top10_share", "net_wealth_top10_share")  # la medida del modelo que tiene una estadística oficial igual
VARIANTS = (
    ("net", "Con una red", {"net": 5000}),
    # la misma cantidad de fortuna en diez golpes: diez veces más sucesos, cada uno de la décima parte
    ("many_small", "Muchos golpes pequeños", {"events": 31, "factor": round(2**0.1, 4)}),
)

TURNS = 2  # al año
NUMBERS = 4  # por persona, antes de los sucesos: dos de talento, el desempate y el orden de salida


def steps_of(p: dict) -> int:
    return TURNS * int(p["years"])


def draws(p: dict) -> int:
    """Cada persona tiene su tramo de la secuencia: con más gente en la mesa, a las primeras les pasa lo mismo."""
    return int(p["people"]) * (NUMBERS + 2 * steps_of(p))


def run(p: dict, u: np.ndarray) -> Run:
    trials, people, steps = len(u), int(p["people"]), steps_of(p)
    row = np.arange(trials)
    u = u.reshape(trials, people, NUMBERS + 2 * steps)
    normal = np.sqrt(-2 * np.log(1 - u[..., 0])) * np.cos(2 * np.pi * u[..., 1])
    talent = np.clip(p["talent"] + p["talent_spread"] * normal, 0, 100)
    lot = u[..., 2]
    event, grasp = u[..., NUMBERS::2], u[..., NUMBERS + 1 :: 2]

    # con un 10 % en manos del 10 % más rico, todo el mundo empieza igual; lo que pasa de ahí se lo reparten los de arriba
    top = max(1, round(people / 10))
    started_top = np.zeros((trials, people), dtype=bool)
    np.put_along_axis(started_top, np.argsort(u[..., 3], axis=1)[:, :top], True, axis=1)
    moved = (p["richest_tenth"] - 10) / 90
    capital = np.full((trials, people), p["start"] * (1 - moved)) + started_top * (people * p["start"] * moved / top)

    chance = p["events"] / steps
    lucky = event < chance * p["good_events"] / 100
    setback = (event < chance) & ~lucky
    seized = lucky & (grasp < talent[..., None] / 100)
    history = np.zeros((trials, people, steps + 1))
    history[..., 0] = capital
    for t in range(steps):
        capital = np.where(seized[..., t], capital * p["factor"], np.where(setback[..., t], capital / p["factor"], capital))
        history[..., t + 1] = capital = np.maximum(capital, p["net"])

    # quien va en cabeza en cada paso; los empates, a suertes
    first = history >= history.max(axis=1, keepdims=True) * (1 - 1e-9)
    leader = np.argmax(np.where(first, lot[..., None], -1), axis=1)
    winner = leader[:, -1]
    place = (talent > talent[row, winner][:, None]).sum(axis=1)
    log = {
        "p": p, "talent": talent, "history": history, "lucky": lucky, "seized": seized, "setback": setback,
        "winner": winner, "place": place, "started_top": started_top, "tied": first[..., -1].sum(axis=1) > 1,
        # el mejor puesto en talento entre quienes empatan en cabeza
        "best_tied": np.where(first[..., -1], (talent[:, None, :] > talent[:, :, None]).sum(axis=2), people).min(axis=1),
    }
    outcome = (place < people // 4).astype(int)
    return Run(outcome, place.astype(float), settled_step(leader), steps, log, clear=~log["tied"])


def _of(log: dict, who: np.ndarray, name: str) -> np.ndarray:
    """Un dato de una persona por mesa: el dinero con que acaba o cuántos sucesos de un tipo le tocan."""
    values = log["history"][..., -1] if name == "end" else log[name].sum(axis=2)
    return values[np.arange(len(who)), who]


def _number(value: float) -> float | int:
    value = round(float(value), 2)
    return int(value) if value == int(value) else value


def facts(run: Run, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo que el guion puede contar de mil mesas. `base` es la corrida sin cambios, para comparar mesa a mesa."""
    log, p = run.log, run.log["p"]
    end, start = log["history"][..., -1], log["history"][..., 0]
    trials, people = end.shape
    best, winner = log["talent"].argmax(axis=1), log["winner"]
    everyone = np.sort(end, axis=None)[::-1]
    richest = everyone.size // 10
    tables = lambda condition: _number(np.count_nonzero(condition) * 1000 / trials)  # noqa: E731
    share = lambda condition: _number(100 * condition.mean())  # noqa: E731
    ahead, behind = start.max(), start.min()
    return {
        "everyone": ("Personas en todas las mesas", everyone.size, "personas"),
        "richest_people": ("Personas del 10 % más rico, con todas las mesas juntas", richest, "personas"),
        "top10_share": ("Lo que tiene el 10 % más rico", _number(100 * everyone[:richest].sum() / everyone.sum()), "%"),
        "talents": ("Personas de cada mesa que forman el cuarto con más talento", people // 4, "personas"),
        "others": ("Las demás personas de cada mesa", people - people // 4, "personas"),
        "luck_only": ("Mesas que ganaría un talento si solo contara la suerte", _number(1000 * (people // 4) / people), "mesas"),
        "luck_others": ("Mesas que ganaría otra persona si solo contara la suerte", _number(1000 * (people - people // 4) / people), "mesas"),
        "luck_column": ("Mesas por puesto si solo contara la suerte", _number(1000 / people), "mesas"),
        "best_wins": ("Mesas en que gana la persona con más talento", tables(log["place"] == 0), "mesas"),
        "least_win": ("Mesas en que gana una de las personas con menos talento, el último cuarto", tables(log["place"] >= people - people // 4), "mesas"),
        "best_falls": ("Mesas en que la persona con más talento acaba con menos de lo que tenía", tables(_of(log, best, "end") < start[np.arange(trials), best] * (1 - 1e-9)), "mesas"),
        "best_quarter": ("Mesas en que la persona con más talento acaba con la cuarta parte o menos", tables(_of(log, best, "end") <= start[np.arange(trials), best] / 4 * (1 + 1e-9)), "mesas"),
        "falls": ("Personas que acaban con menos de lo que tenían", share(end < start * (1 - 1e-9)), "%"),
        "falls_below_half": ("Personas que acaban con menos de la mitad de lo que tenían", share(end < start / 2 * (1 - 1e-9)), "%"),
        "typical_end": ("Dinero con que acaba una persona corriente (mediana)", _number(np.median(end)), "€"),
        "typical_winner": ("Dinero con que acaba quien gana una mesa corriente (mediana)", _number(np.median(end.max(axis=1))), "€"),
        "chances": ("Oportunidades que le pasan a cualquiera, de media", _number(log["lucky"].sum(axis=2).mean()), "oportunidades"),
        "setbacks": ("Reveses que le caen a cualquiera, de media", _number(log["setback"].sum(axis=2).mean()), "reveses"),
        "winner_chances": ("Oportunidades que le pasan a quien gana, de media", _number(_of(log, winner, "lucky").mean()), "oportunidades"),
        "winner_setbacks": ("Reveses que le caen a quien gana, de media", _number(_of(log, winner, "setback").mean()), "reveses"),
        "ties": ("Mesas con empate en cabeza, que se sortean", tables(log["tied"]), "mesas"),
        "ties_to_talent": ("Mesas en que ganaría otra persona si los empates fueran para quien más talento tiene", tables(log["best_tied"] >= people // 4), "mesas"),
        "kept": ("Lo que queda del dinero tras un revés", _number(100 / p["factor"]), "%"),
        "started_top": ("Mesas en que gana alguien que salió entre los más ricos", tables(log["started_top"][np.arange(trials), winner]), "mesas"),
        "top_people": ("Personas que salen arriba en cada mesa", int(log["started_top"][0].sum()), "personas"),
        "top_start": ("Dinero con que empieza cada persona de arriba", _number(ahead), "€"),
        "rest_start": ("Dinero con que empieza cada una de las demás", _number(behind), "€"),
        # cuántas veces más hay que doblar, sin ningún revés, para pasar a quien salió arriba y no se ha movido
        "doublings": ("Golpes buenos de ventaja que hacen falta para pasar a quien salió arriba", int(math.floor(math.log(ahead / behind, p["factor"]) + 1e-9)) + 1, "golpes"),
        "same_winner": ("Mesas en que gana la misma persona que sin el cambio", tables(winner == base.log["winner"]), "mesas"),
    }


def trial_facts(run: Run, trial: int, base: Run) -> dict[str, tuple[str, float, str]]:
    """Lo mismo, de una sola mesa: quien gana, la persona con más talento, la que acaba peor y quien ganaría sin cambiar nada."""
    log = run.log
    talent, end = log["talent"][trial], log["history"][trial, :, -1]
    said = {}
    for key, name, who in (("winner", "quien gana", int(log["winner"][trial])), ("best", "la persona con más talento", int(talent.argmax()))):
        said |= {
            f"{key}_place": (f"Puesto en talento de {name}", int((talent > talent[who]).sum()) + 1, "puesto"),
            f"{key}_talent": (f"Oportunidades que aprovecha, de cada cien, {name}", _number(talent[who]), "%"),
            f"{key}_start": (f"Dinero con que empieza {name}", _number(log["history"][trial, who, 0]), "€"),
            f"{key}_end": (f"Dinero con que acaba {name}", _number(end[who]), "€"),
            f"{key}_chances": (f"Oportunidades que le pasan a {name}", int(log["lucky"][trial, who].sum()), "oportunidades"),
            f"{key}_seized": (f"Oportunidades que aprovecha {name}", int(log["seized"][trial, who].sum()), "oportunidades"),
            f"{key}_setbacks": (f"Reveses que le caen a {name}", int(log["setback"][trial, who].sum()), "reveses"),
        }
    said["usual_end"] = ("Dinero con que acaba quien gana esta mesa con las reglas de siempre", _number(end[base.log["winner"][trial]]), "€")
    said["poorest_end"] = ("Dinero con que acaba quien menos tiene", _number(end.min()), "€")
    said["falls"] = ("Personas que acaban con menos de lo que tenían", int((end < log["history"][trial, :, 0] * (1 - 1e-9)).sum()), "personas")
    said["chances"] = ("Oportunidades que cruzan la mesa", int(log["lucky"][trial].sum()), "oportunidades")
    said["setbacks"] = ("Reveses que caen en la mesa", int(log["setback"][trial].sum()), "reveses")
    return said


def events(run: Run, trial: int) -> list[dict]:
    """La mesa, con los carriles de más a menos talento, y una línea por suceso, en orden."""
    log, history = run.log, run.log["history"][trial]
    order = np.argsort(-log["talent"][trial], kind="stable")
    talents = len(order) // 4
    lines = [
        {
            "kind": "lanes",
            "years": int(log["p"]["years"]),
            "steps": run.steps,
            "tokens": [
                {"talent": round(float(log["talent"][trial, who]), 1), "role": "cooperates" if lane < talents else "observes", "capital": round(float(history[who, 0]), 4)}
                for lane, who in enumerate(order)
            ],
        }
    ]
    for t in range(run.steps):
        for lane, who in enumerate(order):
            if not (log["lucky"][trial, who, t] or log["setback"][trial, who, t]):
                continue
            before, after = history[who, t], history[who, t + 1]
            if log["seized"][trial, who, t]:
                result = "seized"
            elif log["lucky"][trial, who, t]:
                result = "missed"
            else:
                result = "caught" if after > before / log["p"]["factor"] + 1e-9 else "setback"  # la red no le deja caer del todo
            lines.append({"kind": "event", "step": t + 1, "token": lane, "result": result, "capital": round(float(after), 4)})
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
