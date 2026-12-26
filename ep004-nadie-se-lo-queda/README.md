# ¿Qué pasa cuando cinco amigos quieren un único chollo de 12.000 € y nadie pone una regla antes de empezar?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`friend_feud_auction.py`](friend_feud_auction.py). Cinco amigos, un solo local a precio de amigo y 30 días para decidir quién se lo queda. Repetimos su pelea en 1.000 mundos: ¿cuántas veces gana alguien de verdad?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python friend_feud_auction.py
```

La semilla es **202604**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202604, 1000 ensayos
  Nadie sale ganando: 942 de 1000 (con un 95 % de confianza, entre el 92.6 y el 95.5 %)
  Alguien sale ganando: 58 de 1000 (con un 95 % de confianza, entre el 4.5 y el 7.4 %)

[…]

Huella de todos los resultados: 1c94ae688f8c4fe141d3829fccb86aeb9804c838993fb461d069dfd055e2196c
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python friend_feud_auction.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- De la literatura académica salen los mecanismos: la escalada con coste hundido (Shubik), el sabotaje entre rivales (Tullock, Lazear), rechazar un trato injusto (Güth y otros), el castigo costoso (Fehr y Gächter), la aversión a la pérdida (Kahneman y Tversky) y el sobre cerrado con compensación (Knaster y Steinhaus).
- Reglas del tablero, nuestras: el valor del local, los 30 días, lo que cuesta cada trámite y cada veto, y el carácter de cada amigo. No son medidas de personas reales.
- Un «ganador neto» es quien se queda el local habiendo gastado menos de lo que vale.
- La partida que se ve de cerca es de las del centro: el mundo 506 de 1.000, ordenados por el dinero que se quema.
- La regla de los sobres cerrados supone que cada uno escribe lo que el local vale de verdad para él. Con un poco de fricción también se ha probado, y es la cifra que sale en el vídeo.
- No simula el cariño, las disculpas ni a quien da un paso al lado el primer día: eso existe, y rompe la espiral.

## Fuentes

- Martin Shubik (1971). The Dollar Auction game: a paradox in noncooperative behavior and escalation. Journal of Conflict Resolution, 15 (1), 109-111. https://doi.org/10.1177/002200277101500111
- Edward P. Lazear (1989). Pay Equality and Industrial Politics. Journal of Political Economy, 97 (3), 561-580. https://doi.org/10.1086/261616
- Werner Güth, Rolf Schmittberger y Bernd Schwarze (1982). An experimental analysis of ultimatum bargaining. Journal of Economic Behavior & Organization, 3 (4), 367-388. https://doi.org/10.1016/0167-2681(82)90011-7
- Ernst Fehr y Simon Gächter (2002). Altruistic punishment in humans. Nature, 415, 137-140. https://doi.org/10.1038/415137a
- Hugo Steinhaus (1948). The problem of fair division. Econometrica, 16 (1), 101-104. Presenta el método de Bronisław Knaster y Stefan Banach. https://www.jstor.org/stable/1914289
- Alexander L. Brown, Taisuke Imai, Ferdinand M. Vieider y Colin F. Camerer (2021). Meta-Analysis of Empirical Estimates of Loss-Aversion. CRC TRR 190, Discussion Paper 275. https://epub.ub.uni-muenchen.de/75121/1/275.pdf
- Bonaventura Majolo, Kaye Ames, Rachel Brumpton, Rebecca Garratt, Kate Hall y Natasha Wilson (2006). Human friendship favours cooperation in the Iterated Prisoner's Dilemma. Behaviour, 143 (11), 1383-1395. https://doi.org/10.1163/156853906778987506
- Gordon Tullock (1980). Efficient Rent Seeking. En Toward a Theory of the Rent-Seeking Society, 97-112. https://doi.org/10.1007/978-1-4757-5055-3_2
- Daniel Kahneman y Amos Tversky (1979). Prospect Theory: An Analysis of Decision under Risk. Econometrica, 47 (2), 263-291. https://doi.org/10.2307/1914185
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep004-nadie-se-lo-queda
