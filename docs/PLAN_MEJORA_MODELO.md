# Plan de mejora del modelo de viento — SKBO (Bogotá)

Rama de trabajo: `mejora-modelo-skbo`

## 1. Resumen

**En simple.** El modelo pronostica bien la próxima hora, pero la API le entrega una temperatura equivocada y eso arruina las horas siguientes. Además, la alerta de "cizalladura" salta por cambios normales de viento flojo. Primero se corrige eso, luego se mide bien y después se prueban modelos nuevos.

**En técnico.** Con solo METAR de una estación, tres configuraciones de un modelo de otra familia (gradient boosting) quedan casi en el mismo error que el LSTM. Eso sugiere que el límite está más en la información disponible que en la arquitectura. Las apuestas principales son quitar errores, cambiar el objetivo y sumar datos externos.

```
Fase 0      Fase 1       Fase 2        Fase 3        Fase 4        Fase 5
Corregir ─► Medir ─────► Modelo ─────► Alerta ─────► Datos ──────► Entrega
bugs        con reglas   directo       útil          externos      a la API
            fijas        y probab.
```

## 2. Datos de esta rama

| Archivo | Contenido | Estado |
|---|---|---|
| `data/raw/skbo_metar.xlsx` | Fuente original, estación 417 | Sin cambios |
| `data/raw/DATOS_CRUDOS.csv` | 171.918 reportes, todos SKBO, 2006-07 a 2026-04 | **Reemplazado.** Antes, el 91 % era SKBQ (Barranquilla) |
| `data/Processed/DATOS_PROCESADOS.csv` | Viento extraído de SKBO | Sin cambios, era correcto |
| `data/Processed/DATOS_ENTRENAMIENTO.csv` | Formato antiguo (`u`, `v`) | No es el que usó el modelo actual; se regenera en la fase 1 |
| `data/NewData/skbo.xlsx` | Copia con el texto METAR vacío desde 2008 | No usar |

Se regenera con `python pipelines/construir_dataset_skbo.py`.

## 3. Diagnóstico: dónde puede mejorar el modelo

Validación en 2025 (8.730 horas). Se reproduce con `python -m experimentos.diagnostico_modelo`. Menor es mejor. La dirección excluye viento variable (VRB) y menor de 3 kt.

| Método | Vel. H+1 | Vel. H+3 | Vel. H+6 | Dir. H+1 | Dir. H+3 | Dir. H+6 |
|---|---|---|---|---|---|---|
| Persistencia (repetir el último dato) | 1,63 | 2,35 | 3,07 | 38,4° | 56,4° | 71,9° |
| Climatología (promedio por mes y hora) | 1,70 | 1,70 | 1,70 | 51,5° | 51,5° | 51,5° |
| **LSTM como corría en la API antes de la fase 0** | 1,34 | 2,17 | 2,46 | 34,0° | 48,6° | 63,5° |
| LSTM con la última temperatura (arreglo) | 1,34 | 1,56 | 1,93 | 34,0° | 40,9° | 50,5° |
| LSTM con temperatura futura real (notebook)* | 1,34 | 1,47 | 1,51 | 34,0° | 39,8° | 43,5° |
| GBM directo, mismas 5 variables | 1,33 | 1,51 | 1,58 | 34,4° | 41,2° | 44,5° |
| GBM directo + hora y día del año | 1,32 | 1,49 | 1,55 | 34,2° | 40,2° | 43,5° |
| GBM directo + presión, VRB, TS, CB | 1,32 | 1,49 | 1,55 | 34,1° | 40,3° | 43,2° |

\* No es alcanzable en producción: usa información del futuro.

### Puntos de mejora

| # | Hallazgo | Evidencia | Prioridad |
|---|---|---|---|
| M1 | La API usa temperatura de hace unas 10 h como futura (`_get_exog` en `app/model.py`). **Corregido en la fase 0** | Velocidad a H+6: 2,46 contra 1,93 kt | Crítica |
| M2 | El notebook evalúa con temperatura futura real | 1,51 kt reportables, 1,93 alcanzables con este modelo | Crítica |
| M3 | El pipeline por lotes escala dos veces y puede sobrescribir los scalers. **Corregido en la fase 0** | `preparar_datos_lstm.py`, `normalizar_con_scaler` | Crítica |
| M4 | La regla de 30° o 10 kt entre horas no describe un peligro | Se cumple en 40 % de las horas; 65 % de los casos con 5 kt o menos | Alta |
| M5 | El modelo casi no detecta esos cambios | Recall 0,05 con el arreglo; 0,10 con temperatura futura | Alta |
| M6 | El pronóstico autorregresivo acumula error | El GBM directo, sin datos futuros, gana a H+6 | Alta |
| M7 | El modelo no conoce la hora ni la época del año | Agregarlas baja la dirección a H+6 de 44,5° a 43,5° | Media |
| M8 | Subestima el viento fuerte | Real 15,7 kt; predicho 10,3 kt (casos de 15 kt o más) | Alta |
| M9 | VRB se rellena con la dirección anterior como si fuera real | 22,5 % de las horas de 2025 | Alta |
| M10 | Hay valores imposibles en el entrenamiento | Temperatura hasta 717 °C, rocío hasta 809 °C | Media |
| M11 | Se interpolan seno y coseno en huecos y se entrena con esos valores | 1,5 % de las horas | Baja |
| M12 | El entrenamiento solo existe en un notebook con rutas locales | Difícil de reproducir | Alta |

## 4. Reglas de evaluación (se fijan antes de experimentar)

1. **Sin futuro:** solo se usa lo que ya estaba publicado al emitir el pronóstico.
2. **Validación móvil:** entrenar hasta el año N-1 y validar en N, con N = 2022, 2023, 2024 y 2025.
3. **Prueba final cerrada:** 2026 no se usa para elegir. Ya fue consultado en el notebook y en el análisis inicial, así que la prueba más limpia serán los METAR posteriores al 9 de abril de 2026.
4. **Siempre contra tres rivales:** persistencia, climatología y LSTM corregido.
5. **Mejora real:** el intervalo del 95 % de la diferencia (bootstrap por bloques de días) no debe incluir el cero.
6. **Varias semillas:** las redes se entrenan con al menos 3 semillas y se reporta media y dispersión.

| Qué se mide | Métrica |
|---|---|
| Velocidad | MAE en kt; MAE y sesgo aparte para 10 kt o más y 15 kt o más |
| Dirección | Error circular sin VRB, para 3 kt o más y 8 kt o más |
| Probabilidades | Brier, curva de calibración, CRPS o pérdida de cuantiles |
| Alertas | Precisión, recall, CSI, falsas alarmas por semana y AP |

## 5. Criterios de adopción

El modelo solo se adopta si cumple **los dos límites en cada uno de los seis tramos**. Un promedio de 0 a 6 h no basta, porque una buena primera hora puede ocultar las demás.

| Variable | Límite | Cómo se verifica |
|---|---|---|
| Dirección | Error medio (MAE) **menor de 30°** | Error circular; horas con viento de 3 kt o más y sin VRB |
| Velocidad | Error medio (MAE) **menor de 5 kt** | Todas las horas observadas |

Fuente: requisito del equipo. La rama `joaquin` lo atribuye al RAC 12; **falta anotar el numeral exacto** y confirmar si la norma pide error medio o un porcentaje mínimo de aciertos.

### Cómo se valida cada ventana

```
Ventana 0 = momento del pronóstico (último METAR disponible)

 0 ──► 1 ──► 2 ──► 3 ──► 4 ──► 5 ──► 6
   H+1   H+2   H+3   H+4   H+5   H+6
    │     │     │     │     │     │
    └─────┴─────┴──┬──┴─────┴─────┘
        cada tramo se compara con su METAR real
        y debe cumplir por separado
```

1. Se emite un pronóstico completo **desde cada hora del año**, no cada 6 h, para cubrir todas las horas del día.
2. Se compara H+k con lo observado k horas después. El modelo no recibe nada posterior a la ventana 0.
3. Cumple solo si el **límite superior del 95 %** del error queda bajo el umbral (bootstrap por días). Así no se aprueba por azar.
4. Se informa también el porcentaje de horas dentro de 30° y de 5 kt, y el error con 8 kt o más.
5. Debe cumplirse en cada año de la validación móvil y en la prueba final.

### Estado actual (2025, 8.730 pronósticos)

Se reproduce con `python -m experimentos.criterios_adopcion`.

| Tramo | Velocidad LSTM | Velocidad GBM | Dirección LSTM | Dirección GBM | Dir. GBM con 8 kt o más | ¿Cumple? |
|---|---|---|---|---|---|---|
| 0→1 | 1,34 | 1,32 | 34,0° | 32,8° | 26,6° | Velocidad sí, dirección no |
| 1→2 | 1,45 | 1,43 | 38,0° | 38,0° | 32,6° | Velocidad sí, dirección no |
| 2→3 | 1,56 | 1,49 | 40,9° | 39,5° | 34,2° | Velocidad sí, dirección no |
| 3→4 | 1,68 | 1,53 | 43,9° | 41,4° | 35,6° | Velocidad sí, dirección no |
| 4→5 | 1,81 | 1,54 | 47,2° | 42,0° | 36,6° | Velocidad sí, dirección no |
| 5→6 | 1,93 | 1,55 | 50,5° | 42,5° | 37,4° | Velocidad sí, dirección no |

LSTM = modelo actual con el arreglo de temperatura. GBM = modelo directo de esta prueba.

- **Velocidad:** ya cumple con holgura. Hasta repetir el último dato cumple (3,07 kt a H+6), así que este límite no distingue un buen modelo. Se vigila aparte el viento de 15 kt o más.
- **Dirección:** es el reto. No cumple en ningún tramo.
- **Antecedente:** la rama `joaquin` reporta 29,2° a H+1 en 2026. Se midió con pronósticos cada 6 h y contando VRB como dirección real. Modelos de ese mismo notebook dan cerca de 31° en 2025, de modo que no es un cumplimiento estable.

### Tres caminos para cumplir en dirección

| Camino | Qué se sabe hoy | Costo |
|---|---|---|
| A. Mejorar el modelo con datos externos (E11, E12) | Sin probar. Con solo METAR, dos familias de modelos superan 38° desde H+2 | Conseguir datos |
| B. Acotar el criterio a viento de 8 kt o más | Cumple 0→1 (26,6°); el resto queda entre 32,6° y 37,4° | La DINAV debe aceptarlo |
| C. Publicar dirección solo cuando hay confianza (E14) | Cumple los seis tramos, con cobertura baja | Horas sin pronóstico de dirección |

Resultado inicial del camino C:

| Tramo | Horas con dirección publicada | Error medio publicado |
|---|---|---|
| 0→1 | 42,0 % | 22,8° |
| 1→2 | 19,9 % | 22,9° |
| 2→3 | 10,3 % | 22,5° |
| 3→4 | 6,6 % | 21,9° |
| 4→5 | 5,5 % | 21,4° |
| 5→6 | 4,4 % | 21,4° |

El error queda muy por debajo de 30°, así que el corte es conservador. Calibrarlo con un año distinto al de validación puede ampliar la cobertura.

## 6. Plan de trabajo

### Fase 0 — Corregir lo que está mal
- [x] Usar la última temperatura conocida en `_get_exog` y en `obtener_exogenas_futuras` (M1).
- [x] Quitar el doble escalado y exigir una opción explícita (`--fit-scalers`) para reajustar scalers (M3).
- [x] Filtrar temperatura y rocío fuera de rango (M10). La presión no es entrada del modelo; se filtrará si se agrega en E2.
- [x] Rechazar reportes de otro aeropuerto en la ingesta y el preprocesamiento.
- [x] Corregir el cambio de mes en METAR enviados por el usuario y rechazar datos de más de 3 h.
- [x] Devolver 503 si SIMFAC falla y un `/health` que falle sin modelo.
- [x] Pruebas unitarias sin red para cada punto (`tests/test_fase0.py`).
- [x] Hallado durante la fase: exigir 20 horas realmente observadas (la interpolación permitía pasar con 2 reportes).
- [x] Hallado durante la fase: ordenar por fecha antes de rellenar VRB y conservar el signo bajo cero (`M01`).

**Listo cuando:** la API reproduce la fila "LSTM con la última temperatura" y las pruebas pasan sin internet. **Cumplido el 2026-12-23**, sin probar aún contra SIMFAC real ni desplegar.

El modelo entrenado no cambió: M10 solo protege los datos nuevos hasta que se reentrene.

### Fase 1 — Base reproducible
- [ ] Un solo módulo de preprocesamiento para entrenamiento, pipeline y API.
- [ ] Tratar VRB como categoría propia, no como dirección inventada (M9).
- [ ] Marcar horas imputadas y excluirlas del objetivo y de las métricas (M11).
- [ ] Corregir la ingesta: por defecto lee `skbo.csv`, cuyas columnas y separador no coinciden con el dataset maestro.
- [ ] Usar la hora del propio METAR: SIMFAC marca los reportes de las :30 con la hora anterior.
- [ ] Script de entrenamiento con configuración y semillas (M12).
- [ ] Script de evaluación con las reglas de la sección 4 y los criterios de la sección 5.

**Listo cuando:** un comando genera el dataset, otro entrena y otro produce la tabla comparativa.

### Fase 2 — Mejor pronóstico de viento
Pruebas E1 a E7. **Listo cuando** un modelo supera con significancia al LSTM corregido en H+3 y H+6 sin empeorar H+1, y se conoce qué tramos cumplen los criterios de la sección 5.

### Fase 3 — Alerta útil
- [ ] Renombrar la alerta actual a "cambio significativo de viento".
- [ ] Acordar con la DINAV qué evento importa y cuántas falsas alarmas se toleran.
- [ ] Pruebas E8 a E10.

**Listo cuando:** la alerta supera a la climatología en AP y sus probabilidades están calibradas.

### Fase 4 — Datos externos
Pruebas E11 a E13. Es la fase con más potencial para superar el límite actual, pero depende de conseguir los datos.

### Fase 5 — Entrega
- [ ] Prueba final una sola vez, con datos posteriores al 9 de abril de 2026. **Solo se adopta si cumple la sección 5 en los seis tramos.**
- [ ] Ficha del modelo con usos, límites y métricas.
- [ ] Publicar en la API con versión nueva y opción de volver a la anterior.
- [ ] Registrar pronósticos y observaciones para vigilar el error semanal.

## 7. Pruebas para mejorar el modelo

Todas se comparan con el LSTM corregido y con el GBM directo.

| ID | Hipótesis | Qué se prueba | Se adopta si |
|---|---|---|---|
| E1 | Predecir cada hora de una vez evita acumular error | LSTM y GRU con 6 salidas directas | Mejora H+3 y H+6 |
| E2 | La hora y la época ayudan | Seno y coseno de hora y día del año | Mejora dirección a H+6 |
| E3 | Es más fácil aprender el cambio que el valor | Predecir la diferencia con persistencia o climatología | Mejora H+1 |
| E4 | Seno y coseno pierden la fuerza del viento | Predecir componentes `u` y `v`, o a lo largo y a través de la pista | Mejora dirección con 8 kt o más |
| E5 | El error cuadrático aplana los extremos | Pérdida por cuantiles y más peso al viento fuerte | Reduce el sesgo con 15 kt o más sin empeorar el MAE total más de 2 % |
| E6 | 20 h puede no ser la mejor ventana | Ventanas de 6, 12, 24 y 48 h | Mejora con significancia |
| E7 | Combinar modelos reduce el error | Promedio de LSTM directo y GBM | Mejora sobre el mejor individual |
| E8 | Predecir el evento es mejor que derivarlo del viento | Clasificador de giro de 60° o más con 8 kt o más | Supera el AP de la climatología |
| E9 | El viento fuerte sí es anticipable | Clasificador de 15 kt o más en 6 h | Supera el AP de la climatología y está calibrado |
| E10 | `WS` del METAR sirve como etiqueta real | Clasificador de `WS` en 1, 3 y 6 h | Supera el AP de la climatología en cada año de validación |
| E11 | Las estaciones vecinas ven llegar el cambio | METAR de aeropuertos cercanos vía SIMFAC | Mejora H+1 a H+3 |
| E12 | Un modelo atmosférico aporta el futuro que falta | Pronósticos GFS o ECMWF **tal como se emitieron** (no reanálisis) | Mejora H+3 y H+6 |
| E13 | La cizalladura real exige otros sensores | LLWAS, radar, rayos o reportes de pilotos | Hay datos históricos suficientes |
| E14 | El modelo sabe cuándo su dirección es confiable | Publicar dirección solo si el error esperado es bajo, con el corte calibrado en otro año | Cumple menos de 30° en los seis tramos con la cobertura mínima que acuerde la DINAV |

### Primeros resultados de las alertas (2025, próximas 6 h)

AP mide qué tan bien se ordenan los casos raros; más alto es mejor.

| Evento | Frecuencia | AP climatología | AP GBM | Lectura |
|---|---|---|---|---|
| Viento de 15 kt o más | 2,3 % | 0,143 | **0,361** | Prometedor (E9) |
| Giro de 60° o más con 8 kt o más | 3,5 % | 0,125 | 0,148 | Ganancia pequeña (E8) |
| `WS` reportado | 8,2 % | 0,092 | 0,101 | Señal muy débil (E10) |

Son resultados de un solo año y con pocos eventos (46, 55 y 158 horas). Falta confirmarlos con la validación móvil.

## 8. Orden recomendado

1. Fase 0 completa.
2. Fase 1 completa.
3. E1 + E2, el cambio con mejor relación entre esfuerzo y beneficio.
4. E9 y E5, para viento fuerte.
5. E12 y E11, si se consiguen los datos.
6. E14, para cumplir el límite de dirección donde el modelo es confiable.
7. E3, E4, E6, E7, E8 y E10 según lo que muestren las anteriores.

## 9. Riesgos y decisiones pendientes

| Tema | Detalle | Quién decide |
|---|---|---|
| Criterio de dirección | Confirmar el numeral del RAC 12, si se mide como error medio, y si se excluyen VRB y viento flojo | Equipo y DINAV |
| Definición de cizalladura | El METAR horario no mide un fenómeno que dura segundos o minutos | Equipo y DINAV |
| Reportes `WS` | Pasaron de 54 en 2024 a 185 en 2025; puede haber cambiado la forma de reportar | Consultar a SIMFAC |
| Datos externos | Acceso a LLWAS, radar y reportes de pilotos | DINAV |
| DVC | El remoto es una carpeta local; el CSV nuevo está en Git, pero falta `dvc push` | Quien tenga el remoto |
| Uso operacional | Es apoyo a la decisión, no reemplaza sistemas certificados | DINAV |

## 10. Registro de experimentos

| Fecha | ID | Cambio | Vel. H+1/H+3/H+6 | Dir. H+1/H+3/H+6 | Decisión |
|---|---|---|---|---|---|
| 2026-12-23 | Base | LSTM actual con última temperatura | 1,34 / 1,56 / 1,93 | 34,0 / 40,9 / 50,5 | Referencia |
| 2026-12-23 | Piloto | GBM directo + hora y día | 1,32 / 1,49 / 1,55 | 34,2 / 40,2 / 43,5 | Rival a superar |
