# Todos empiezan con lo mismo. ¿Quién acaba rico?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`talent_vs_luck.py`](talent_vs_luck.py). Veinte personas, 10.000 euros para cada una y cuarenta años por delante. Lo repetimos 1.000 veces y lo comparamos con la riqueza de los hogares de España y México. ¿Gana quien más talento tiene?

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python talent_vs_luck.py
```

La semilla es **2018**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 2018, 1000 ensayos
  Gana otra persona: 674 de 1000 (con un 95 % de confianza, entre el 64.4 y el 70.2 %)
  Gana un talento: 326 de 1000 (con un 95 % de confianza, entre el 29.8 y el 35.6 %)

[…]

Huella de todos los resultados: 909463f24ecb2324c54b07b1eb3028e2379d08feeb676aa360e017b96da5a1f2
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python talent_vs_luck.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- Nadie hereda, ahorra, aprende, envejece ni paga impuestos.
- El talento es un solo número: cada cuánto se aprovecha una oportunidad.
- Los sucesos caen por separado y sin mirar a quién.
- Los empates en cabeza se sortean: si fueran siempre para quien más talento tiene, 674 mesas bajarían a 504.
- La red no la paga nadie.
- Cada encuesta mide la riqueza a su manera: no es una clasificación de países.

## Fuentes

- Alessandro Pluchino, Alessio Emanuele Biondo y Andrea Rapisarda (2018). Talent versus Luck: The Role of Randomness in Success and Failure. Advances in Complex Systems, 21 (3-4), 1850014. https://doi.org/10.1142/S0219525918500145
- Banco de España (2026). Principales resultados de la Encuesta Financiera de las Familias (EFF) 2024. Banco de España, Dirección General de Economía, 16-4-2026. https://www.bde.es/f/webbe/GAP/Secciones/SalaPrensa/IntervencionesPublicas/DirectoresGenerales/economia/Arc/Fic/IIPP-2026-04-15-lopez-es-or.pdf
- INEGI (2026). Encuesta Nacional sobre las Finanzas de los Hogares (ENFIH) 2023. Reporte de resultados 76/26. Instituto Nacional de Estadística y Geografía, 18-12-2026. https://www.inegi.org.mx/contenidos/saladeprensa/boletines/2026/enfih/ENFIH2023_RR.pdf
   Cálculo propio, 49,4 %: con la tabla 9 y la gráfica 15a: (5 % × 2.566 + 5 % × 6.913) / 958,8
- Andreas Fagereng, Luigi Guiso, Davide Malacrino y Luigi Pistaferri (2020). Heterogeneity and Persistence in Returns to Wealth. Econometrica, 88 (1), 115-170. https://doi.org/10.3982/ECTA14835
- Marc Keuschnigg, Arnout van de Rijt y Thijs Bol (2023). The plateauing of cognitive ability among top earners. European Sociological Review, 39 (5), 820-833. https://doi.org/10.1093/esr/jcac076
