# ¿Se puede vivir en un país donde nadie se fía de nadie?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`trust_guarantee.py`](trust_guarantee.py). En unos sitios dejas el portátil en la mesa y te vas al baño. En otros, el boli del banco lleva cadena. Metimos a 24 personas en una plaza y repetimos el experimento 1.000 veces: sin nadie que responda, 971 mercados se congelan. ¿Cuánto hay que responder para salvar nueve de cada diez?

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python trust_guarantee.py
```

La semilla es **20270112**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 20270112, 1000 ensayos
  La confianza aguanta: 618 de 1000 (con un 95 % de confianza, entre el 58.7 y el 64.8 %)
  Nadie se decide: 299 de 1000 (con un 95 % de confianza, entre el 27.1 y el 32.8 %)
  Manda quien rompe: 83 de 1000 (con un 95 % de confianza, entre el 6.7 y el 10.2 %)

[…]

Huella de todos los resultados: 0bd4964cd74dcf5b64ea2dc12513cbf7e17aee18239c0f7a876d7bde9a999093
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python trust_guarantee.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

## Qué simplifica

- Quien pierde toda la confianza deja de cumplir. No se hace estafador: se cierra. Pero a su vecino le duele lo mismo, y así se contagia.
- El árbitro torpe es un supuesto nuestro, no la medida de ningún país. En el 20 % de sus respuestas, reclamar le cuesta confianza a la víctima aunque le den la razón. En el 10 % se equivoca: el castigo le cae a la víctima, y quien engañó sigue igual.
- También son nuestros la red de andar por casa (alguien responde el 30 % de las veces) y los tramposos del principio, tres o cuatro por plaza. Al mover cada supuesto un 20 % arriba y abajo, la conclusión se cae en dos casos: si solo responden el 24 %, España baja de seiscientas dieciocho plazas a 410.
- España, México y Perú solo cambian la confianza de salida. Lo demás es igual para los tres, y un país es mucho más que eso. Otra encuesta, Latinobarómetro 2024, da más confianza a México (26 %) y a Perú (10 %): con ella, Perú sigue necesitando cuatro puntos más que España.
- Los cuatrocientos kilómetros, el móvil a mitad de precio, el boli de treinta céntimos y el piso de estudiantes son ejemplos inventados. El depósito de las plataformas es historia real, no un resultado de la simulación.

## Fuentes

- Ernst Fehr y Simon Gächter (2002). Altruistic punishment in humans. Nature, 415, 137-140. https://doi.org/10.1038/415137a
- World Values Survey y European Values Study (2024). Integrated Values Surveys: «most people can be trusted». Our World in Data. https://ourworldindata.org/grapher/self-reported-trust-attitudes
- Benedikt Herrmann, Christian Thöni y Simon Gächter (2008). Antisocial Punishment Across Societies. Science, 319, 1362-1367. https://doi.org/10.1126/science.1153808
- Corporación Latinobarómetro (2024). Informe Latinobarómetro 2024: la democracia resiliente. Latinobarómetro. https://www.latinobarometro.org
- MercadoLibre, Inc. (2009). Form 10-K 2008: MercadoPago, el pago retenido hasta que llega el paquete. U.S. Securities and Exchange Commission. https://www.sec.gov/Archives/edgar/data/1099590/000136231009002931/c81635e10vk.htm
- Mil Ensayos (2026). Cifras de los ejemplos: inventadas para explicar, no son datos. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep002-nadie-se-fia
