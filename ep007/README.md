# ¿Qué receta para la vivienda aguanta mejor quince años en la misma calle si cinco amigos llevan cinco portales iguales, cada uno con la suya?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`housing_war_spain.py`](housing_war_spain.py). Cinco amigos, cinco bloques idénticos en la misma calle y 1.000 vecinos buscando piso: ¿qué receta de vivienda aguanta 15 años?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

Para jugar sin instalar nada, descarga [`index.html`](index.html) y ábrelo en el navegador: cinco portales, cinco palancas y el Pacto de las Dos Llaves.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python housing_war_spain.py
```

La semilla es **202607**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202607, 1000 ensayos
  Gana quien suma puertas nuevas: 389 de 1000 (con un 95 % de confianza, entre el 35.9 y el 42.0 %)
  Gana otra de las cuatro recetas: 469 de 1000 (con un 95 % de confianza, entre el 43.8 y el 50.0 %)
  Nadie acaba con el bloque lleno, limpio y más dinero: 142 de 1000 (con un 95 % de confianza, entre el 12.2 y el 16.5 %)

[…]

Huella de todos los resultados: 3f8a8ee20f9cee12a494f5a7d13729ab8e0b937d099c4cd6a04d54f8ef791416
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python housing_war_spain.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

Las cuentas y las cifras del vídeo tienen su prueba: `.venv/bin/python -m unittest test_housing_war_spain.py`.

## Qué simplifica

- De fuentes públicas salen las leyes y los órdenes de magnitud: Fedea, Esade, Banco de España, INE y la Ley de Arrendamientos Urbanos. Las conductas de los personajes y de los vecinos, cuánto reacciona la oferta a los precios y los metros muertos que se pueden rehabilitar son supuestos nuestros: no miden a personas reales.
- La partida que se ve de cerca está calibrada por nosotros para contar esta historia, dados incluidos. El azar de verdad está en los 1.000 barrios, que se sortean con la misma semilla para todos.
- Rubén no gana siempre: en 389 de cada 1.000 barrios acaba con más patrimonio que nadie, el bloque lleno y sin sanciones. Contando solo el dinero, el más rico es Jymmy en 340, Rodrigo en 333 y Rubén en 243.
- La ventaja de Rubén es frágil: al mover los supuestos se rompe en 12 de las 44 pruebas. También se dice en el vídeo.
- La ley limita la garantía adicional en los contratos de vivienda; el aval de 12 meses de Rodrigo es una regla del relato, no un modelo de contrato. El Pacto de las Dos Llaves es un experimento, no una propuesta legal ni un consejo financiero.
- Todo va en euros de poder de compra constante, en una sola calle inventada. No simula herencias, mudanzas a otras ciudades ni cambios de tipos de interés.

## Fuentes

- Fernando Pinto (2026). La Ley 12/2023 por el derecho a la vivienda: un primer balance a partir de la aplicación desigual del control de rentas en España (Apuntes 2026/15). Fedea. https://documentos.fedea.net/pubs/ap/2026/ap2026-15.pdf
- Dmitry Khametshin, David López Rodríguez y Luis Pérez García (2024). El mercado del alquiler de vivienda residencial en España: evolución reciente, determinantes e indicadores de esfuerzo (Documento Ocasional 2432). Banco de España. https://www.bde.es/f/webbe/SES/Secciones/Publicaciones/PublicacionesSeriadas/DocumentosOcasionales/24/Fich/do2432.pdf
- Instituto Nacional de Estadística (2026). Salarios del empleo principal, Encuesta de Población Activa 2025. INE. https://www.ine.es/dyngs/Prensa/dsEPA2025.pdf
- Jefatura del Estado (1994). Ley 29/1994, de Arrendamientos Urbanos. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-1994-26003
- Wikipedia (2026). Goodhart's law. Wikipedia. https://en.wikipedia.org/wiki/Goodhart%27s_law
- Jose García Montalvo, Joan Monras y Josep Maria Raya (2023). Los efectos de la limitación de precios de los alquileres en Cataluña. Esade EcPol. https://www.esade.edu/ecpol/wp-content/uploads/2023/02/Esade_ControlAlq.pdf
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep007
