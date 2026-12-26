# 6 personas cobran el mismo sueldo durante 5 años. ¿Quién acaba mejor?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`paycheck_tournament.py`](paycheck_tournament.py). Seis personajes con el mismo sueldo, los mismos gastos y las mismas averías durante 60 nóminas. Repetimos su campeonato 1.000 veces: ¿quién acaba mejor en euros de verdad, y quién acaba pidiendo la hora?
Experimento educativo con datos públicos y reglas explícitas. No es asesoramiento financiero.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python paycheck_tournament.py
```

La semilla es **202603**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202603, 1000 ensayos
  Lucas acaba por delante de Mateo: 658 de 1000 (con un 95 % de confianza, entre el 62.8 y el 68.7 %)
  Mateo acaba por delante de Lucas: 342 de 1000 (con un 95 % de confianza, entre el 31.3 y el 37.2 %)

[…]

Huella de todos los resultados: 0d9445413a1b805c623be085df04256b5185084806f4531de6660bc39c5692e6
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python paycheck_tournament.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- Datos públicos: el sueldo neto medio (INE), la inflación (INE y Banco Mundial), los tipos de las tarjetas, los plazos y los depósitos (Banco de España) y la bolsa mundial desde 1990 (Fama y French).
- Reglas del tablero, nuestras: que tres cuartas partes del sueldo sean gastos fijos, los 600 € de salida, cada cuánto se rompe algo y cuánto cuesta, y lo que hace cada personaje. Nadie es así todo el tiempo.
- El Año Tormenta cae en las 1.000 vidas a propósito, y es un trimestre de los de verdad. Sin él, Mateo le gana a Lucas en 742.
- Lucas tiene la mejor mediana, pero no gana siempre: queda primero en 327 vidas, y Valeria, en 373. Ella mide su rebaja desde el primer día; si la midiera desde el máximo, compraría en más de la mitad de las vidas y ella acabaría por delante de Lucas más veces que al revés.
- Si Mateo vende en plena caída, deja de comprar hasta que la bolsa se recupera. Cuánto cuestan de verdad los nervios se discute: por eso en el vídeo salen dos estudios que no coinciden.
- No hay ascensos, mudanzas, hijos, ayudas ni impuestos por vender. Y las compras a plazos se quedan en casa, pero aquí no cuentan como dinero.

## Fuentes

- Richard H. Thaler y Shlomo Benartzi (2004). Save More Tomorrow: Using Behavioral Economics to Increase Employee Saving. Journal of Political Economy, 112 (S1), S164-S187. https://doi.org/10.1086/380085
- Instituto Nacional de Estadística (2024). Salary Structure Survey 2022. Main results (Encuesta de Estructura Salarial). INE. https://www.ine.es/en/metodologia/t22/ees_prinre22_en.pdf
- Instituto Nacional de Estadística (2026). Índice de Precios de Consumo. Tasa de variación del índice general nacional. INE. https://www.ine.es/jaxiT3/Tabla.htm?t=76134
- Banco Mundial (2026). World Development Indicators: Inflation, consumer prices (annual %). Banco Mundial. https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG?locations=ES-MX
- Banco de España (2026). Boletín Estadístico, cuadro 19.4: tipos de interés de los créditos nuevos a hogares. Banco de España. https://www.bde.es/webbe/es/estadisticas/compartido/datos/pdf/a1904.pdf
- Banco de España (2026). Boletín Estadístico, cuadro 19.6: TAE de los créditos nuevos. Banco de España. https://www.bde.es/webbe/es/estadisticas/compartido/datos/pdf/a1906.pdf
- Banco de España (2026). Boletín Estadístico, cuadro 19.7: tipos de interés de los depósitos nuevos. Banco de España. https://www.bde.es/webbe/es/estadisticas/compartido/datos/pdf/a1907.pdf
- Banco de España (2026). Encuesta Financiera de las Familias (EFF) 2024: métodos, resultados y cambios desde 2022. Banco de España, Documentos Ocasionales, 2610. https://www.bde.es/wbe/es/publicaciones/analisis-economico-investigacion/documentos-ocasionales/encuesta-financiera-de-las-familias-eff-2024-metodos-resultados-y-cambios-desde-2022.html
- Instituto Nacional de Estadística (2026). Encuesta de Condiciones de Vida 2025. Resultados definitivos. INE. https://www.ine.es/dyngs/Prensa/ECV2025.htm
- Eugene F. Fama y Kenneth R. French (2026). Fama/French Developed 3 Factors: la bolsa de 23 países desarrollados, mes a mes. Kenneth R. French Data Library. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Jon A. Fulkerson, Bradford Jordan, Timothy B. Riley y Qing Yan (2026). Bad Timing Does Not Cost Investors 15% of Their Funds’ Returns: An Examination of Morningstar’s “Mind the Gap” Study. Financial Analysts Journal, 82 (3). https://doi.org/10.1080/0015198X.2026.2657253
- Jeffrey Ptak (2026). Mind the Gap 2026. Morningstar. https://www.morningstar.com/en-us/business/insights/research/mind-the-gap
- Mil Ensayos (2026). Cifras de los diálogos: escritas para explicar o para hacer reír, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep003-torneo-fin-de-mes
