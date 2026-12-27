# ¿Qué pasa si cinco amigos desde los quince años empiezan a los veinte con cero euros y el mismo sueldo, y cada uno intenta hacerse rico a su manera hasta los cuarenta y cinco?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`wealth_betrayal_25y.py`](wealth_betrayal_25y.py). Cinco amigos de la infancia, 0 € y el mismo primer sueldo: ¿quién llega a los 45 con más dinero, y con quién lo celebra?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python wealth_betrayal_25y.py
```

La semilla es **202606**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202606, 1000 ensayos
  Jymmy acaba con más que Rubén: 639 de 1000 (con un 95 % de confianza, entre el 60.9 y el 66.8 %)
  Rubén acaba con más que Jymmy: 361 de 1000 (con un 95 % de confianza, entre el 33.2 y el 39.1 %)

[…]

Huella de todos los resultados: 89e8314276906bdfe4a773329e9ee2955463b70fa27b7573b495afdf5cd59f54
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python wealth_betrayal_25y.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- De fuentes públicas salen la rentabilidad de la bolsa, el Euríbor, la inflación y los tramos del IRPF. Las conductas, las probabilidades de los dados y los daños de cada traición son supuestos nuestros: no miden a personas reales.
- La partida que se ve de cerca está calibrada por nosotros para contar esta historia, dados incluidos. El azar de verdad está en los 1.000 futuros, que se sortean con la misma semilla para todos.
- Los recuentos dependen de esos supuestos. En los 1.000 futuros, Jymmy gana la corona en 527 y Rubén en 382: la vía agresiva no siempre sale mal, y también se dice en el vídeo.
- Todo va en euros de poder de compra constante. Los precios, los pisos y los sueldos son redondos y de ejemplo.
- La opción de compra sobre el piso y la cláusula de los amigos son piezas del relato, no un modelo de contrato: en la vida real un juez podría anularlas. Esto no es consejo legal ni financiero.
- No simula herencias, parejas, hijos ni enfermedades, y los 10 hilos de amistad son una regla del tablero, no una medida.

## Fuentes

- Banco de España (2024). El análisis de la riqueza en España: 20 años de la Encuesta Financiera de las Familias. Banco de España. https://www.bde.es/wbe/es/noticias-eventos/blog/el-analisis-de-la-riqueza-en-espana-20-anos-de-la-encuesta-financiera-de-las-familias.html
- Instituto Nacional de Estadística (2026). Índice de precios de consumo: variación anual, serie IPC290750. INE. https://servicios.ine.es/wstempus/js/ES/DATOS_SERIE/IPC290750?nult=300
- Comisión Nacional del Mercado de Valores (2024). Decálogo del inversor. Consejo 5: evitar los chiringuitos financieros. CNMV. https://internet.cnmv.es/DOCPortal/Inversor/Decalogo/C5_EvitarChiringuitos.pdf
- Wikipedia (2026). Goodhart's law. Wikipedia. https://en.wikipedia.org/wiki/Goodhart%27s_law
- Wikipedia (2026). Principal–agent problem. Wikipedia. https://en.wikipedia.org/wiki/Principal%E2%80%93agent_problem
- Wikipedia (2026). Prospect theory. Wikipedia. https://en.wikipedia.org/wiki/Prospect_theory
- Wikipedia (2026). Money illusion. Wikipedia. https://en.wikipedia.org/wiki/Money_illusion
- Jefatura del Estado (2006). Ley 35/2006, del Impuesto sobre la Renta de las Personas Físicas, artículos 63 y 66. Boletín Oficial del Estado. https://www.boe.es/buscar/act.php?id=BOE-A-2006-20764
- Wikipedia (2026). Chainstore paradox. Wikipedia. https://en.wikipedia.org/wiki/Chainstore_paradox
- Wikipedia (2026). Survivorship bias. Wikipedia. https://en.wikipedia.org/wiki/Survivorship_bias
- Banco Central Europeo (2026). Euríbor a un año, media mensual. Banco Central Europeo. https://data-api.ecb.europa.eu/service/data/FM/M.U2.EUR.RT.MM.EURIBOR1YD_.HSTA?format=csvdata
- Elroy Dimson, Paul Marsh y Mike Staunton (2025). Stocks have far outperformed over the past 125 years (UBS Global Investment Returns Yearbook 2025). Cambridge Judge Business School. https://www.jbs.cam.ac.uk/2025/report-stocks-have-far-outperformed-over-the-past-125-years/
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep006-cinco-amigos-veinticinco-anos
