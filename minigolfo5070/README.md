# Minigolfo en una RTX 5070

Para el siguiente entrenamiento, consulta **[Eco con pares](ECO.md)**. Incluye comandos CUDA, reanudación, presupuesto y evaluación de los cinco cortes. El control original y sus variantes se reproducen a continuación.

El candidato es un Qwen3 denso inicializado desde cero. Tiene 15 capas, ancho 640, 10 cabezas de consulta y 2 de clave/valor de 64 dimensiones, SwiGLU de 1.792, pre-RMSNorm, QK-Norm y RoPE de base 10.000. La cabeza del vocabulario comparte pesos con el embedding. El contexto es de 1.000 tokens.

Las 15 capas distribuyen el cómputo en más bloques que el GPT de referencia. GQA reduce las proyecciones de clave y valor, lo que permite dedicar más parámetros al MLP. Muon se aplica a las matrices de los bloques y AdamW a los embeddings y las escalas de normalización. Es una comparación de recetas completas. La migración a una arquitectura nativa de Transformers permite evaluar y verificar los pesos con las herramientas del proyecto.

| Configuración final | Valor |
|---|---:|
| Parámetros totales y activos | 76.862.720 |
| Filas del primer parquet, en orden | 500.000 |
| Tokens objetivo | 500.000.000 |
| Actualizaciones × filas por lote | 5.000 × 100 |
| Semilla inicial | 101 |
| FLOPs estimados | 293.295.249.408.000.000 |
| Fracción del presupuesto | 97,77 % |

## Entrenar

Desde la raíz del repositorio con Python 3.12 y un driver NVIDIA compatible con CUDA 12.8. Instala la [rueda CUDA de PyTorch](https://pytorch.org/get-started/previous-versions/#v280) y las dependencias de entrenamiento y evaluación.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r minigolfo5070/requirements.txt
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python minigolfo5070/train.py --presupuesto
```

En Windows, activa el mismo entorno con `.venv\Scripts\Activate.ps1`. Los comandos de Python se mantienen. El entrenador descarga por defecto el parquet oficial de la revisión fijada o acepta una copia local con `--datos RUTA`. Verifica el SHA-256 del archivo y el del tokenizador al cargar los datos.

Prueba el microlote en la RTX con dos actualizaciones de la arquitectura completa. El entrenamiento usa autocast BF16, acumulación de gradientes, pesos y estados del optimizador en FP32, y entropía cruzada en FP32.

```bash
python minigolfo5070/train.py --pasos 2 --microbatch 5
```

Si el microlote cabe, lanza la ejecución oficial en otro directorio, que el entrenador elige automáticamente. Si la prueba agota la memoria, repítela con `--microbatch 2` y una salida nueva, y usa ese mismo microlote en la ejecución oficial. El lote efectivo siempre es de 100 filas.

```bash
python minigolfo5070/train.py --microbatch 5
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/minigolfo5070/final-muon-s101 --device cuda:0 --batch-size 4
python leaderboard/preparar_envio.py --nombre qwen3-muon-5070 --run resultados/minigolfo5070/final-muon-s101 --eval resultados/minigolfo5070/final-muon-s101/eval_bpb
```

El entrenamiento ocupa cerca de 3 GB de disco entre los cinco modelos, el estado de reanudación y sus escrituras temporales, aparte del corpus y el entorno de Python. El flujo por defecto usa SDPA en modo eager. `--compile` está disponible para probar por separado en Linux con Triton. Para recuperar una interrupción, repite el comando de entrenamiento en el mismo directorio. Se conserva el último estado guardado cada 100 pasos, en cada corte o en una pausa solicitada con `--hasta`. Usa `--hasta`, con el comando final, si quieres detener la ejecución y luego continuar con el mismo calendario. `--pasos` crea una prueba parcial con su propio calendario.

El evaluador usa el prefijo EOS (`prefix_token_id=1`) y calcula el BPB de los 600 documentos, los cuatro BPB por lengua y el agregado oficial. Deja los JSON originales en `eval_bpb`, junto con `evolucion_bpb.json` y `tabla_bpb.md`. El valor que debe bajar es **1,1688 BPB ponderado**.

## Variantes sobre Qwen3 + Muon

Las dos variantes usan la misma inicialización del tronco, 500 M de tokens en orden, lote efectivo de 100 filas y calendario de LR que el [envío de control](https://github.com/cervanteslabs/parametro-golfo/pull/69). Evalúa los cinco cortes en FP32, con el tokenizador y el prefijo EOS oficiales.

- `--variante normuon` divide las consultas en dos grupos de cinco cabezas y las claves en dos grupos de una cabeza. Escala la actualización con la raíz cuarta inversa de un segundo momento del gradiente (β₂ = 0,95), por columnas en la expansión del MLP y por filas en las demás matrices. Restaura la norma de cada actualización y mantiene las tasas y momentum del control. La normalización se inspira en [NorMuon V4](https://github.com/cervanteslabs/parametro-golfo/pull/67).
- `--variante copia` mezcla la distribución del vocabulario con una cabeza de copia causal de ancho 64. La cabeza asigna probabilidad a los tokens visibles del documento y reinicia al llegar a EOS. Una puerta aprendida regula la mezcla. El checkpoint incluye el adaptador de Transformers y se evalúa con `trust_remote_code=True`. La idea se inspira en [Cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) y [Pointer Sentinel](https://arxiv.org/abs/1609.07843).

```bash
python minigolfo5070/train.py --variante normuon --microbatch 10
python minigolfo5070/train.py --variante copia --microbatch 10
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/minigolfo5070/final-normuon-s101 --device cuda:0 --batch-size 4 --model-args-extra dtype=float32
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/minigolfo5070/final-copia-s101 --device cuda:0 --batch-size 4 --model-args-extra dtype=float32,trust_remote_code=True
```

Para publicar, sube los cinco directorios `ck_010` a `ck_100` a un repositorio de modelos en Hugging Face. Completa los campos pendientes de `envio.json` con los autores, el commit público del código, la revisión de los pesos y el aporte respecto al baseline. Ejecuta `python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/qwen3-muon-5070` y sigue la [guía del leaderboard](../leaderboard/README.md). La PR del leaderboard solo incluye la carpeta del envío.

Para repetir una de las mejores propuestas con tres semillas, añade `--semilla 102` y `--semilla 103` en sendas ejecuciones y evalúa sus salidas `final-muon-s102` y `final-muon-s103` por separado.

## Presupuesto y cortes

Para cada fila, los tokens 0 a 999 son la entrada y los tokens 1 a 1.000 son los objetivos. Los microlotes son divisiones contiguas de cada lote. El entrenador comprueba el límite antes de actualizar pesos. La estimación matricial suma 6ND, atención y Muon, con dos FLOPs por multiplicación y suma. El término de atención cuenta ambas matrices cuadradas completas incluso cuando el kernel omite el triángulo causal.

| Componente | Cálculo | FLOPs |
|---|---|---:|
| Proyecciones y vocabulario | 6 × parámetros × tokens | 230.588.160.000.000.000 |
| QK y AV | 12 × capas × ancho × contexto × tokens | 57.600.000.000.000.000 |
| Newton–Schulz | Por matriz de lados a ≤ b, 10 × a² × (2b + a) por actualización | 5.107.089.408.000.000 |

La estimación matricial sigue la convención del proyecto. Las operaciones escalares de normalización, softmax, activaciones y actualizaciones quedan fuera del desglose. La reserva frente al tope es de 6,70 × 10¹⁵ FLOPs. Los costes de evaluación se registran aparte del entrenamiento.

| Corte | Paso | Tokens | FLOPs acumulados |
|---|---:|---:|---:|
| 10 % | 500 | 50.000.000 | 29.329.524.940.800.000 |
| 25 % | 1.250 | 125.000.000 | 73.323.812.352.000.000 |
| 50 % | 2.500 | 250.000.000 | 146.647.624.704.000.000 |
| 75 % | 3.750 | 375.000.000 | 219.971.437.056.000.000 |
| 100 % | 5.000 | 500.000.000 | 293.295.249.408.000.000 |

Calentamiento lineal durante 100 pasos. Muon usa LR máximo 0,014, momentum que sube de 0,85 a 0,95 y decay 0,02. AdamW usa betas (0,9, 0,96), LR máximo 0,0025 con decay 0,1 en los embeddings y LR 0,008 en las escalas. El LR mantiene la meseta hasta el 55 % de la ejecución y baja linealmente al 3 % del máximo. El gradiente global se recorta a 1.

## Pruebas a escala reducida

Los perfiles `gpt-local` y `qwen-local` conservan la arquitectura de sus familias con cuatro capas y 192 canales. GPT usa el LR y el calendario del baseline. `qwen-local --adamw-local` mantiene el mismo modelo con AdamW y un calendario coseno. Para elegir la receta se usa la entropía cruzada de 32 filas del propio parquet, a partir de la fila 4.097, fuera de todos los prefijos de entrenamiento de la prueba. El evaluador BPB del proyecto se usa para comprobar la exportación y la integración del flujo.

```bash
python minigolfo5070/train.py --perfil gpt-local --dispositivo cpu --pasos 64 --microbatch 4
python minigolfo5070/train.py --perfil qwen-local --dispositivo cpu --pasos 64 --microbatch 4
python minigolfo5070/train.py --perfil qwen-local --adamw-local --dispositivo cpu --pasos 64 --microbatch 4
```

Para reproducir las pruebas de la RX 7600 en Windows, crea un entorno separado con Python 3.12. Instala `torch-directml==0.2.5.dev240914`, `numpy<2`, `pyarrow==20.0.0` y `transformers==4.57.6`. Usa `--dispositivo directml`. La puntuación BPB se ejecuta en el entorno de evaluación normal.

| Modelo y receta | Dispositivo | Tokens de entrenamiento | Pérdida local (nats/token) |
|---|---|---:|---:|
| GPT reducido, receta del baseline | CPU | 512.000 | 7,7382 |
| Qwen3 reducido, AdamW | CPU | 512.000 | 7,6129 |
| Qwen3 reducido, Muon y AdamW | CPU | 512.000 | 6,8756 |
| Qwen3 reducido, Muon y AdamW | RX 7600 | 512.000 | 6,8755 |
| GPT reducido, receta del baseline | CPU | 2.048.000 | 6,9258 |
| Qwen3 reducido, AdamW | RX 7600 | 2.048.000 | 6,7151 |
| Qwen3 reducido, Muon y AdamW | RX 7600 | 2.048.000 | 5,8491 |

Todas estas pruebas usan la semilla 101. El GPT reducido tiene 4,93 M de parámetros y el Qwen3 reducido, 4,72 M. A igual cantidad de tokens, sus estimaciones de cómputo difieren en un máximo de 3,3 %. Para repetir la prueba larga, cambia `--pasos 64` por `--pasos 256` en los comandos anteriores. En Qwen3, la prueba de AdamW también cambia el LR y el calendario. La mejora observada corresponde a la receta del optimizador y su calendario en conjunto.

Para comprobar la evaluación se puntuó el último checkpoint del Qwen3 reducido con Muon (512.000 tokens) sobre los 600 documentos de BPB v1.2 con lm-eval 0.4.13. El evaluador validó el tokenizador, los recuentos y el prefijo, y guardó 2,4056 en ES, 2,8747 en CA, 2,8492 en GL y 3,1198 en EU (2,7310 ponderado). El BPB a escala Minigolfo queda por medir con el entrenamiento de 500 M en la RTX.

Con la arquitectura final se hicieron dos actualizaciones de 100.000 tokens en DirectML, con guardado y reanudación entre las dos, y se recargaron los pesos como Qwen3 desde safetensors. También se comprobó la retropropagación en BF16 en CPU con una secuencia corta y la causalidad del checkpoint al cambiar el sufijo de una entrada. El microlote y el rendimiento de CUDA quedan por medir en la RTX.

La arquitectura toma como referencia [la galería de Sebastian Raschka](https://sebastianraschka.com/llm-architecture-gallery/). La receta se inspira en [Cauce](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101), [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y el algoritmo de [Muon](https://github.com/KellerJordan/Muon). Se conservan las [licencias y atribuciones del corpus y el examen](../README.md#licencia-y-contribuciones).
