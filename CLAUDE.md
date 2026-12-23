# Predicción de viento — El Dorado (SKBO)

API y pipeline que pronostican dirección y velocidad del viento de 1 a 12 h (6 por defecto) con un LSTM y reportes METAR. Proyecto MIAD, Grupo 7, para la DINAV. Es apoyo a la decisión, no un sistema certificado.

Las preferencias generales están en el `CLAUDE.md` global; aquí solo va lo propio de este proyecto.

## Lo primero que hay que saber

- **El aeropuerto es SKBO (Bogotá).** El repo se llama `...SKBQ` (Barranquilla) por error histórico. No uses SKBQ en código, datos ni ejemplos nuevos.
- **La alerta `windshear` no mide cizalladura real.** Marca cambios de 30° o 10 kt entre horas del pronóstico; se cumple en el 40 % de las horas. No la presentes como detección de peligro.
- **La fuente de verdad del trabajo pendiente es [docs/PLAN_MEJORA_MODELO.md](docs/PLAN_MEJORA_MODELO.md)** (fases, experimentos E1-E14, criterios). Léelo antes de tocar el modelo. `RESUMEN_EJECUTIVO.md` es divulgativo y tiene afirmaciones desactualizadas.

## Mapa

| Ruta | Qué es |
|---|---|
| `app/` | API FastAPI: `main.py` (rutas), `preprocessing.py` (METAR → features), `model.py` (inferencia), `schemas.py` |
| `pipelines/` | Flujo por lotes: descarga → preparación → predicción. `validacion_metar.py` filtra aeropuerto y rangos |
| `experimentos/` | `diagnostico_modelo.py` y `criterios_adopcion.py`: origen de las métricas del plan |
| `models/` | `best_model_20h.h5`, `scaler_X.pkl`, `scaler_y.pkl`: van juntos, no se cambian por separado |
| `docs/experimentos_notebooks/08_*.ipynb` | Único lugar donde está el entrenamiento del modelo actual |

## Comandos

Ejecutar siempre desde la raíz: las rutas son relativas.

```bash
# Entorno (Python 3.11)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-dev.txt ruff

# Pruebas sin red (unos 30 s): obligatorias tras tocar app/ o pipelines/
.venv/bin/python -m pytest tests/test_fase0.py -q

# API local y pruebas de integración (consultan SIMFAC real)
.venv/bin/uvicorn app.main:app --port 8000
BASE_URL=http://localhost:8000 .venv/bin/python -m pytest tests/test_predict.py -q

# Métricas (unos 2 min cada una; se pueden correr a la vez con OMP_NUM_THREADS=3)
.venv/bin/python -m experimentos.diagnostico_modelo
.venv/bin/python -m experimentos.criterios_adopcion

# Pipeline por lotes (el primer paso usa red; los tres sobrescriben data/Processed/)
.venv/bin/python pipelines/ventana_metar.py --oaci SKBO --hours 50
.venv/bin/python pipelines/preparar_datos_lstm.py
.venv/bin/python pipelines/prediccion_lstm.py
```

Para probar sin ensuciar Git, usa `--output` con una ruta temporal. `test_predict.py` se omite si no hay servidor: "skipped" no significa que pasó.

## Contrato del modelo (no romper)

- Entrada `(20, 5)`, en este orden: `dir_sin, dir_cos, intensidad_kt, temperatura, rocio`. Salida: las tres primeras.
- Serie horaria en UTC. La dirección se trata siempre como circular (seno/coseno y diferencia angular).
- Los datos se escalan **una sola vez** con los scalers de `models/`. `preparar_datos_lstm.py --fit-scalers` los **sobrescribe**: solo al entrenar un modelo nuevo.
- Temperatura y rocío futuros no se conocen: se repite el último valor. Nunca uses filas del historial como si fueran futuro.
- El preprocesamiento está duplicado en `app/preprocessing.py` y `pipelines/preparar_datos_lstm.py`. Un cambio en uno va también en el otro, hasta que la fase 1 los unifique.
- Errores de la API: 400 si los METAR del usuario no sirven, 503 si falla SIMFAC o falta el modelo.

## Datos

| Archivo | Estado |
|---|---|
| `data/raw/skbo_metar.xlsx` | **Fuente original.** 171.918 reportes SKBO, 2006-07 a 2026-04 |
| `data/raw/DATOS_CRUDOS.csv` | Solo SKBO en esta rama. Se regenera con `pipelines/construir_dataset_skbo.py` |
| `DATOS_CRUDOS.csv` en `main`, su backup y `data/raw/DATOS_PROCESADOS.csv` local | **No usar:** cerca del 91 % es SKBQ |
| `data/Processed/DATOS_PROCESADOS.csv` | SKBO, solo viento |
| `data/Processed/DATOS_PROCESADOS_temp_roc.csv` | Lo lee el notebook 08. Existe solo en local: no borrar |
| `data/Processed/DATOS_ENTRENAMIENTO.csv` | Formato antiguo (`u`, `v`); no es el del modelo actual |
| `data/NewData/skbo.xlsx` | **No usar:** 95 % de los textos METAR vacíos |

- Antes de usar un archivo, comprueba el aeropuerto con `filtrar_aeropuerto`.
- `.gitignore` excluye los CSV nuevos; los ya versionados siguen en Git. No agregues datos con `git add -f` sin acordarlo.
- El remoto de DVC es una carpeta local (`../../dvc-remote`): `dvc pull` no funciona en otra máquina.

## Evaluación

- Partición temporal: entrenamiento 2013-2024, validación 2025. **2026 no se usa para elegir modelos.**
- Compara siempre con persistencia, climatología y el LSTM corregido.
- Reporta por hora (H+1 a H+6), nunca solo el promedio. Dirección: error circular, sin VRB y con 3 kt o más.
- Un modelo se adopta si el límite superior del 95 % cumple **en los seis tramos**: dirección < 30° y velocidad < 5 kt.
- Registra cada experimento en la sección 10 del plan.

Referencia (2025, LSTM con última temperatura):

| | H+1 | H+3 | H+6 | Límite |
|---|---|---|---|---|
| Velocidad (kt) | 1,34 | 1,56 | 1,93 | < 5, cumple |
| Dirección (°) | 34,0 | 40,9 | 50,5 | < 30, **no cumple** |

Las métricas del notebook 08 son optimistas: usan temperatura futura real.

## Ramas y despliegue

- Render despliega desde la rama **`api`**, no desde `main`. Un push a `api` puede publicar en producción: requiere aprobación explícita.
- `mejora-modelo-skbo` contiene la fase 0 (correcciones). Hasta fusionarla, `main` y `api` conservan los errores.
- `omar`, `edwinr`, `joaquin` y `Tatiana` son ramas del equipo muy divergentes: consúltalas, no las fusiones.

## Convenciones y deuda conocida

- Código y mensajes en español, siguiendo el estilo del archivo que edites.
- `ruff` aún reporta avisos previos. Deja limpio lo que toques; no reformatees archivos completos en un cambio funcional.
- Los scalers se guardaron con scikit-learn 1.6.1 y se cargan con 1.8.0: el aviso es conocido. Regenerarlos exige reentrenar.
- Siguiente trabajo: fase 1 (preprocesamiento único, VRB como categoría, entrenamiento en script con semillas).

## Agente y skill del proyecto

- `data-scientist` (`.claude/agents/`): útil para diseñar y revisar experimentos. Pásale las reglas de "Evaluación".
- `senior-data-scientist` (`.claude/skills/`): solo como guía general. **No uses sus `scripts/`:** son plantillas vacías que devuelven éxito sin calcular nada. Tampoco apliques sus metas de Kubernetes, latencia o usuarios.
