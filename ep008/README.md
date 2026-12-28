# ¿Cuánto le queda a cada uno si cinco amigos trabajan cinco años como autónomos con las reglas fiscales españolas, y qué cambia con las europeas?

El modelo de este episodio de «Mil Ensayos», en un solo archivo: [`autonomo_tax_grinder.py`](autonomo_tax_grinder.py). Cinco amigos, 15.000 € cada uno y cinco años de autónomos en España, contra un sexto jugador que se sabe el BOE: ¿cuánto les queda?
Experimento educativo de teoría de juegos con reglas explícitas. Personajes y situación inventados.

Para jugar sin instalar nada, descarga [`index.html`](index.html) y ábrelo en el navegador: mete lo que facturas y mira cuánto te queda aquí y con la franquicia europea del IVA.

## Repite los 1.000 ensayos

Con Python 3.12, desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python autonomo_tax_grinder.py
```

La semilla es **202608**. Tarda unos segundos, y empieza y acaba así:

```text
Semilla 202608, 1000 ensayos
  Nunca se queda a cero: 780 de 1000 (con un 95 % de confianza, entre el 75.3 y el 80.5 %)
  Se queda a cero algún mes y sigue abierto: 117 de 1000 (con un 95 % de confianza, entre el 9.9 y el 13.8 %)
  Cierra antes de cinco años: 103 de 1000 (con un 95 % de confianza, entre el 8.6 y el 12.3 %)

[…]

Huella de todos los resultados: a5eb369fd00b3a6bf39fba120031e92e390e2a1a9998f5cbf8d9fc690fef7277
Es la del vídeo
```

En medio van la prueba de estrés, las reglas cambiadas y los países. Para tener todas las cifras que oyes en el vídeo, también las de las mesas que se ven de cerca, guárdalas en un archivo:

```bash
.venv/bin/python autonomo_tax_grinder.py resultados.json
```

La huella resume todos los resultados: si coincide, es que coincide todo. Calculada con Python 3.12.16 y NumPy 2.5.5 en un Mac con chip de Apple. En otro procesador puede variar el último decimal de alguna cuenta, y con él la huella.

Para jugar otras mil, cambia `SEED` al principio del archivo. Los supuestos y los datos de cada país están justo debajo.

Las cuentas y las cifras del vídeo tienen su prueba: `.venv/bin/python -m unittest test_autonomo_tax_grinder.py`.

## Qué simplifica

- Las normas, los tipos, los plazos y las sanciones salen del BOE, la Agencia Tributaria y los tribunales económico-administrativos. Se aplican las de 2027 a los cinco años, en euros sin inflación. Las normas pueden cambiar: esto no es asesoramiento fiscal.
- La partida que se ve de cerca está calibrada por nosotros para contar esta historia, dados incluidos. El azar de verdad está en los 1.000 autónomos, que se sortean con la misma semilla para todos.
- Cuánto aguanta cada caja, quién paga tarde, a quién inspeccionan y quién prefiere firmar son supuestos nuestros: no miden a personas reales. Al mover cada uno un 20 %, la conclusión aguantó en las 28 pruebas.
- El 41 % es la parte de reclamaciones resueltas en 2024 que acabaron con estimación total o parcial en los tribunales económico-administrativos, no en todos los juzgados. Quien reclama suele tener más razón que quien no reclama.
- La rebaja por firmar se aplica solo a la sanción, nunca a la cuota. El tribunal central considera formal el plazo para comunicar una factura impagada, salvo fraude: por eso el caso de Jymmy es el mal camino, no el único.
- La franquicia del IVA tiene umbrales y condiciones distintos en cada país, y quien se acoge no deduce el IVA de sus compras. El modelo usa el máximo que permite la directiva. Las cuatro reglas del final son un experimento, no una propuesta legal.
- Rubén factura más que nadie, y eso explica buena parte de su ventaja. El modelo no mide qué pasa después del quinto año ni cambia el comportamiento de los clientes.

## Fuentes

- Tribunal Económico-Administrativo Central (2025). Memoria de los Tribunales Económico-Administrativos, año 2024. Ministerio de Hacienda. https://www.hacienda.gob.es/es-ES/Areas%20Tematicas/Impuestos/TEAC/Paginas/Memorias%20TEA.aspx
- Jefatura del Estado (1992). Ley 37/1992, del Impuesto sobre el Valor Añadido. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-1992-28740
- Jefatura del Estado (2006). Ley 35/2006, del IRPF. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2006-20764
- Ministerio de Economía y Hacienda (2007). Reglamento del IRPF. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2007-6820
- Jefatura del Estado (2003). Ley 58/2003, General Tributaria. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2003-23186
- Jefatura del Estado (2026). Real Decreto-ley 46/2026: pensiones, bases y cotización para 2027. BOE. https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-26373
- Jefatura del Estado (2026). Real Decreto-ley 43/2026: IVA anual voluntario y pago fraccionado. BOE. https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-24701
- Consejo de la Unión Europea (2020). Directiva (UE) 2020/285: régimen especial de las pequeñas empresas en el IVA. Diario Oficial de la Unión Europea. https://eur-lex.europa.eu/legal-content/ES/TXT/HTML/?uri=CELEX:32020L0285
- Agencia Estatal de Administración Tributaria (2025). Resultados de la Agencia Tributaria en 2024. Agencia Tributaria. https://sede.agenciatributaria.gob.es/
- TeDeclaro (2026). Cuota de autónomos 2027: tabla de tramos. TeDeclaro. https://tedeclaro.com/cuota-autonomos-2027/
- Consejo General de Colegios de Gestores Administrativos (2026). Los gestores administrativos denuncian que España se sigue negando al IVA franquiciado. Consejo de Gestores. https://www.consejogestores.org/noticias/los-gestores-administrativos-denuncian-que-espana-se-sigue-negando-al-iva-franquiciado-pierden-autonomos-y-consumidores/
- Ministerio de Economía y Hacienda (1992). Reglamento del IVA. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-1992-28925
- Jefatura del Estado (2007). Ley 20/2007, Estatuto del trabajo autónomo. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2007-13409
- Ministerio de Economía y Hacienda (2007). Reglamento de gestión e inspección (Modelo 347). BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2007-15984
- TCT Asesores (2026). El Real Decreto-ley 43/2026 aplaza Veri*factu hasta octubre de 2028. TCT Asesores. https://www.tctasesores.com/2026/11/27/el-real-decreto-ley-43-2026-rebaja-el-irpf-a-autonomos-crea-un-iva-anual-y-aplaza-veri-factu-hasta-octubre-de-2028-entre-otras-medidas/
- Jefatura del Estado (2015). Ley 39/2015, del Procedimiento Administrativo Común. BOE. https://www.boe.es/buscar/act.php?id=BOE-A-2015-10565
- Quipu (2025). Cómo solicitar los días de cortesía de la AEAT. Quipu. https://getquipu.com/blog/como-solicitar-los-dias-de-cortesia-de-la-aeat/
- Artículo14 (2026). La Agencia Tributaria ultima un bonus de cerca de 125 millones para su plantilla a cambio de recaudar más. Artículo14. https://www.articulo14.es/economia/la-agencia-tributaria-ultima-un-bonus-de-cerca-de-125-millones-para-su-plantilla-a-cambio-de-recaudar-mas-20260317.html
- Cuatrecasas (2026). IVA: créditos incobrables y factura rectificativa (TEAC de 22 de septiembre de 2026). Cuatrecasas. https://www.cuatrecasas.com/es/spain/fiscalidad/art/iva-creditos-incobrables-factura-rectificativa
- Mil Ensayos (2026). Cifras de los diálogos: escritas para contar la historia. Mil Ensayos. https://github.com/mimibeats1364/mil-ensayos-modelos/tree/main/ep008
