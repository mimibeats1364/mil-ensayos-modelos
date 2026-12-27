# ¿Qué pasa si cinco amigos parten siempre la cuenta a medias durante doce viernes, y qué regla los salva?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`dinner_bill_war.py`](dinner_bill_war.py). Cinco amigos, doce viernes y una pregunta: ¿partimos la cuenta a medias? Repetimos sus cenas con 1.000 cuadrillas: ¿cuántas acaban rotas y qué regla las salva?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python dinner_bill_war.py
```

La semilla es **202605**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202605, 1000 ensayos
  La cuadrilla se rompe: 983 de 1000 (con un 95 % de confianza, entre el 97.3 y el 98.9 %)
  La cuadrilla sigue unida: 17 de 1000 (con un 95 % de confianza, entre el 1.1 y el 2.7 %)

[…]

Huella de todos los resultados: 525180615dca150d451ae4632e138053617979bdfb44ddae5b9e8fac9af13437
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python dinner_bill_war.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- De la literatura académica salen los mecanismos: se pide más cuando la cuenta se parte (Gneezy, Haruvy y Yafe), la desigualdad en contra duele (Fehr y Schmidt), cobrar los favores enfría la amistad (Clark y Mills), y quien une a dos grupos que no se hablan sabe más que ellos (Burt, Akerlof).
- De un experimento real solo sale una cifra: partir la cuenta sube el gasto un 37 %. Todo lo demás son reglas de este tablero, nuestras, ajustadas para que la cuadrilla del vídeo esté en el centro. No son medidas de personas reales.
- Una cuadrilla sigue unida si tras 12 viernes conserva 7 de sus 10 hilos de confianza. Si no, se cuenta como rota.
- La cuadrilla que se ve de cerca es la que tiene todos los valores en su centro: por el dinero que se gasta de más, queda justo en la mitad de las 1.000.
- Son 1.000 cuadrillas, y cada una cena 12 viernes: las 1.000 cenas del título se quedan cortas.
- No simula los sueldos, ni las disculpas, ni a quien invita porque le apetece. Entre amigos que piden parecido, partir la cuenta aguanta mucho mejor: 795 de cada 1.000 siguen unidas, y también sale en el vídeo.

## Fuentes

- Uri Gneezy, Ernan Haruvy y Hadas Yafe (2004). The Inefficiency of Splitting the Bill. The Economic Journal, 114 (495), 265-280. https://doi.org/10.1111/j.1468-0297.2004.00209.x
- Ernst Fehr y Klaus M. Schmidt (1999). A Theory of Fairness, Competition, and Cooperation. The Quarterly Journal of Economics, 114 (3), 817-868. https://doi.org/10.1162/003355399556151
- Margaret S. Clark y Judson Mills (1979). Interpersonal attraction in exchange and communal relationships. Journal of Personality and Social Psychology, 37 (1), 12-24. https://doi.org/10.1037/0022-3514.37.1.12
- Ronald S. Burt (1992). Structural Holes: The Social Structure of Competition. Harvard University Press. https://en.wikipedia.org/wiki/Structural_holes
- George A. Akerlof (1970). The Market for «Lemons»: Quality Uncertainty and the Market Mechanism. The Quarterly Journal of Economics, 84 (3), 488-500. https://doi.org/10.2307/1879431
- Jefatura del Estado (1992). Ley 37/1992, del Impuesto sobre el Valor Añadido, artículo 91.Uno. Boletín Oficial del Estado. https://www.boe.es/buscar/act.php?id=BOE-A-1992-28740
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep005-la-cuenta-a-medias
