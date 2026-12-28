# Si prestas 900 € de palabra a cuatro tipos de amigo, ¿quién nunca te los devuelve?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`friend_loans_game.py`](friend_loans_game.py). Prestas 900 € de palabra a cuatro tipos de amigo. Pasa un año. ¿Quién nunca te los devuelve?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

Para jugar sin instalar nada, descarga [`index.html`](index.html) y ábrelo en el navegador: elige a quién le prestas, cuánto y a qué plazo, y compara el préstamo de palabra con el de tres fechas escritas.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python friend_loans_game.py
```

La semilla es **202609**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202609, 1000 ensayos
  Acaba el año con dinero perdido: 990 de 1000 (con un 95 % de confianza, entre el 98.2 y el 99.5 %)
  Recupera los 3.600 €: 10 de 1000 (con un 95 % de confianza, entre el 0.5 y el 1.8 %)

[…]

Huella de todos los resultados: f94d2e04893e6c86c7467d06980f6f0062b995fc65ea3866e405e1a258412ef6
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python friend_loans_game.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

Las cuentas y las cifras del vídeo tienen su prueba: `.venv/bin/python -m unittest test_friend_loans_game.py`.

## Qué simplifica

- De fuentes publicadas salen la aversión a la pérdida, el experimento de la multa, el castigo que sostiene la cooperación y las encuestas. Los perfiles, las probabilidades y los pesos de cada amigo son supuestos nuestros: no miden a personas reales.
- La partida que se ve de cerca está calibrada a mano para contar la historia. Los porcentajes salen de los 1.000 grupos, sorteados con la semilla 202609.
- En la prueba de estrés, Alex es siempre el primero y Rubén siempre el último. Nacho y Rodrigo se cruzan en dos de las ocho pruebas.
- Con la regla de las tres fechas, el 34 % de las peticiones se retira antes de recibir el dinero: el 87 % se cuenta sobre los préstamos que sí se hicieron.
- Esto no es consejo legal ni financiero.

## Fuentes

- Alexander L. Brown, Taisuke Imai, Ferdinand M. Vieider y Colin F. Camerer (2021). Meta-Analysis of Empirical Estimates of Loss-Aversion. CRC TRR 190, Discussion Paper 275. https://doi.org/10.1257/jel.20221698
- Uri Gneezy y Aldo Rustichini (2000). A Fine is a Price. The Journal of Legal Studies 29(1), 1-17. https://doi.org/10.1086/468061
- Ernst Fehr y Simon Gächter (2002). Altruistic punishment in humans. Nature 415, 137-140. https://doi.org/10.1038/415137a
- Jason Dana, Roberto A. Weber y Jason Xi Kuang (2007). Exploiting moral wiggle room: experiments demonstrating an illusory preference for fairness. Economic Theory 33, 67-80. https://doi.org/10.1007/s00199-006-0153-z
- Linda Dezső y George Loewenstein (2012). Lenders’ blind trust and borrowers’ blind spots: A descriptive investigation of personal loans. Journal of Economic Psychology 33(5), 996-1011; nota de Carnegie Mellon University. https://doi.org/10.1016/j.joep.2012.06.002
- Wikipedia (2026). Prospect theory. Wikipedia. https://en.wikipedia.org/wiki/Prospect_theory
- Banco Mundial (2025). Global Findex: adultos que pidieron dinero prestado a familiares o amigos (fin22b). Banco Mundial. https://api.worldbank.org/v2/country/ESP;MEX;COL;ARG;PER;CHL/indicator/fin22b?source=28&format=json&per_page=200
- Bonaventura Majolo, Kaye Ames, Rachel Brumpton, Rebecca Garratt, Kate Hall y Natasha Wilson (2006). Human friendship favours cooperation in the Iterated Prisoner's Dilemma. Behaviour 143(11), 1383-1395. https://doi.org/10.1163/156853906778987506
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep009
