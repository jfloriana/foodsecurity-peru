# Análisis post hoc

Scripts de los análisis hechos **después** de obtener los resultados del estudio y durante su revisión. **No estaban preespecificados** y no corrigen por multiplicidad. Esta carpeta contiene solo código: no incluye microdatos, predicciones por hogar, modelos ajustados ni archivos de resultados.

## Qué hace cada script

| Script | Qué hace |
|---|---|
| `analisis_revision.py` | Ejecuta la primera ronda por identificador (0 a 17). El 0 comprueba que las métricas de Prueba publicadas se reproducen |
| `comun.py` | Rutas, carga de datos y predicciones, métricas ponderadas, bootstrap y salidas |
| `a_prueba.py` | Con los modelos ya fijados: métricas por clase con IC, calibración, contrastes entre modelos, departamentos, equidad interseccional, errores y clase severa |
| `a_sensibilidad.py` | Umbrales FIES, umbral de decisión, ablación por dominio, imputación y agrupación por conglomerado (reentrena en Desarrollo) |
| `a_otros.py` | Potencia, contribución por dominio, datos técnicos, Rasch, códigos de `POBREZA`, redundancia territorial y respuestas a las preguntas del estudio |
| `rasch.py` | Modelo de Rasch dicotómico por máxima verosimilitud condicional |
| `analisis_ronda2.py` | Ejecuta la segunda ronda por bloques (`s1`, `deriva`, `s2`, `s3`, `s4`, `s5`, `reunir`) |
| `a2_comun.py` | Utilidades de la segunda ronda (bootstrap por conglomerado, partes reanudables) |
| `a2_externa.py` | Validación interna-externa: departamento o región natural excluidos, urbano/rural y cortes por mes de 2025 |
| `a2_deriva.py` | Prevalencia y desempeño por trimestre de entrevista |
| `a2_ablacion.py` | Ablación por dominio e imputación en M1, M4 y M5 |
| `a2_territorio.py`, `a2_lodo_terr.py` | Contribución de cada indicador territorial, con y sin departamento excluido |
| `a2_rasch.py` | Equiparación de la escala a la escala global FIES de la FAO (algoritmo del paquete `RM.weights` transcrito a Python) |
| `a2_pobreza.py` | Comprobación de `POBREZA` contra las líneas oficiales de la Sumaria |
| `a2_consolidar.py` | Reúne las partes en tablas, un JSON y figuras |

## Insumos necesarios

| Insumo | Cómo obtenerlo | Ubicación por defecto (variable para cambiarla) |
|---|---|---|
| ENAHO 2025 (módulos y diccionario) | Portal de microdatos del INEI | `datos_publicos/enaho/2025/extraido/` (`FSAI_DIR_DATOS_PUBLICOS`) |
| Parquet analítico | `foodsecurity_ai/scripts/construir_dataset_enaho.py --base datos_publicos/enaho/2025 --salida datos_publicos/procesado/enaho_analitico.parquet` | `datos_publicos/procesado/enaho_analitico.parquet` (`FSAI_REV_DATOS`) |
| Corrida principal (partición, `resultado_*.json`, `pred_*.npz`, modelos) | `foodsecurity_ai/scripts/entrenar_real_fase2.py --nombre cv_anidada_real` y `post_fase2_real.py` | `foodsecurity_ai/artifacts/fases/cv_anidada_real/` (`FSAI_REV_CORRIDA`) |
| Corrida del flujo clásico (`metricas.csv`; solo análisis 7) | `foodsecurity_ai/train_pipeline.py` | `foodsecurity_ai/artifacts/run_clasico/` (`FSAI_REV_CLASICO`) |
| Comparación territorial (análisis 9 y 13) | `scripts_operacion/lanzar_experimento_medio.py` | `artifacts_experimentos/fases/cmp_terr30/` (`FSAI_REV_CMP`) |
| Resultados agregados publicados | Incluidos en el repositorio | `resultados_agregados/cv_anidada_real/` |

Las dependencias son las de `app_streamlit/requirements-lock.txt`; `psutil` es opcional (solo para anotar la memoria usada).

## Cómo ejecutar

Desde la raíz del repositorio, con Python 3.12:

```bash
python -I -B -X utf8 analisis_posthoc/analisis_revision.py        # primera ronda
python -I -B -X utf8 analisis_posthoc/analisis_ronda2.py          # segunda ronda (requiere la primera)
```

Las salidas se escriben en `analisis_posthoc/salida/` (o en `FSAI_REV_SALIDA`), que git ignora. Los reentrenamientos usan 3 hilos por defecto (`FSAI_N_HILOS`). La segunda ronda tarda del orden de horas.

## Límites que conviene saber

- **La corrida original no se publica** (contiene identificadores de hogar y modelos). Hay que regenerarla. La partición depende de la sal de `hogar_uid` (`FSAI_HOGAR_SALT`) y del entorno, así que las cifras regeneradas pueden no coincidir exactamente con las del estudio.
- **M5 no se reproduce bit a bit al cambiar el número de hilos.** Reentrenado con 3 hilos (el original usó 10), la diferencia máxima de probabilidad fue 0,68 en un hogar y el F1 macro en Validación 0,346 frente a 0,335; el AUC casi no cambió (0,6645 frente a 0,6646). Las diferencias de M5 menores que 0,01 son compatibles con ruido de entrenamiento.
- Los reentrenamientos usan los hiperparámetros guardados, sin nueva búsqueda, y solo Desarrollo y Validación.
- Los intervalos de confianza son bootstrap; no consideran estratos del diseño muestral ni la variabilidad de la búsqueda de hiperparámetros.
- La equiparación con la escala FAO se comprobó contra un ejemplo publicado, no ejecutando el paquete de R. El estándar global proviene de preguntas de 12 meses y la ENAHO pregunta por el mes anterior.
- La validación geográfica y temporal es interna-externa: no hay otra encuesta, país ni año.
- Los cortes por trimestre mezclan posible deriva, estacionalidad y tamaño de entrenamiento.
