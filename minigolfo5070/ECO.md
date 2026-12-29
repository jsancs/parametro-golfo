# Eco con pares · siguiente Minigolfo

**Candidato para una sola RTX 5070 de 12 GiB o 5080.** Se entrena desde cero. El objetivo es mejorar el 1,0771477 BPB del control de copia causal (semilla 101). El BPB de Eco, el rendimiento CUDA y la VRAM real están pendientes. [Estudio, controles y validación local](estudio_eco.md).

## Ejecución desde la raíz

Python 3.12 en Linux, controlador compatible con CUDA 12.8 y al menos 6 GiB de disco libre para corpus, salidas y escrituras temporales, aparte del entorno. Usa una carpeta nueva por ejecución. Se puede omitir `--datos` para descargar el primer parquet con la revisión fijada. Si ya está en disco, añade `--datos RUTA_AL_PARQUET` a los comandos de entrenamiento.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r minigolfo5070/requirements.txt
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python minigolfo5070/train.py --variante eco --pares --presupuesto
```

**Prueba CUDA.** Dos actualizaciones con la arquitectura completa, incluida la recarga de los estados.

```bash
python minigolfo5070/train.py --variante eco --pares --microbatch 5 --semilla 101 --pasos 2 --hasta 1 --salida resultados/smoke-eco-m5
python minigolfo5070/train.py --variante eco --pares --microbatch 5 --semilla 101 --pasos 2 --salida resultados/smoke-eco-m5
```

Comprueba que se completa el paso 2, que la pérdida es finita y revisa `vram_max_gb` (GiB asignados por PyTorch) en `resumen.json`. Queda memoria adicional fuera del asignador. El control de copia anterior llegó a 9,09 GiB en la 5080 con microlote 10. Eco añade tablas de pares y máscaras de coincidencia. Comenzamos con 5 por prudencia. Si no cabe, repite ambas pruebas con 2 y otra ruta, y conserva ese microlote en el entrenamiento. La última fracción de lote se pondera por su tamaño.

**Entrenamiento y reanudación.** Ejecuta el mismo comando después de una interrupción. Una pausa voluntaria admite por ejemplo `--hasta 2000`, que se retira para continuar. `--pasos` cambia el calendario y deja una ejecución parcial.

```bash
python minigolfo5070/train.py --variante eco --pares --microbatch 5 --semilla 101 --salida resultados/eco-pares-s101
```

Guarda `resume.pt` cada 100 pasos, en los cortes y al pausar. Conserva pesos de entrenamiento, ambos optimizadores, paso, tiempo y pico de memoria. El LR, el momentum y el siguiente índice se deducen del paso. El modelo no usa dropout ni muestreo durante los pasos. La reanudación exige las mismas huellas de código, configuración, GPU y versiones. Los checkpoints HF contienen los pesos del paso, el tokenizador y el adaptador de copia. No uses un checkpoint HF para reanudar. Las ejecuciones antiguas se reanudan con su código original.

**Evaluación reglamentaria.** Revisa el [adaptador local](modeling_qwen3_copy.py) antes de autorizar su ejecución. Usa los cinco cortes del entrenamiento completo, en FP32, con el contexto de 1.000 tokens del modelo, `prefix_token_id=1` (EOS), BPB v1.2 y los 600 documentos. El evaluador admite repetición y comprueba la identidad de cada checkpoint.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/eco-pares-s101 --device cuda:0 --batch-size 2 --model-args-extra dtype=float32,trust_remote_code=True --dry-run
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/eco-pares-s101 --device cuda:0 --batch-size 2 --model-args-extra dtype=float32,trust_remote_code=True
```

Revisa `eval_bpb/tabla_bpb.md` y `eval_bpb/evolucion_bpb.json`. Compara el último corte con el control de copia, los otros cuatro cortes y las cuatro lenguas. El agregado usa 0,40 ES y 0,20 para cada una de CA, GL y EU. Para evaluar estabilidad repite con semillas 102 y 103, cambiando también los directorios. Reserva el examen para la evaluación reglamentaria.

## Diseño

- Qwen3 de 15 bloques, ancho 640, GQA 10/2 de 64, SwiGLU de 1.536, QK-Norm, RoPE 10.000, embeddings compartidos y copia causal de ancho 64. La reducción desde las 1.792 unidades del control paga más actualizaciones de Muon y la reserva para tablas.
- En la posición `t`, cada posición de copia `j ≤ t` compite por aportar el token `x[j]`. Se compara el sufijo que termina en `t` con el que termina en `j−1`, de una a cuatro posiciones. Cada coincidencia suma un sesgo a la puntuación de `j`. Si hay alguna coincidencia válida de ese orden, otro sesgo ajusta la puerta, una vez por orden. Los ocho escalares parten de [2,5 · 2,5 · 2 · 1] y [0,3 · 1,2 · 1 · 0,7] y se aprenden con AdamW. La máscara causal se aplica también antes de reducir por fila. Se mantiene una sola distribución de copia.
- El par `(anterior, actual)` se codifica como `37313 × anterior + actual`. Los residuos módulo 65.521 y 65.519 eligen dos vectores de 32 canales. Cada tabla comparte filas, pero los dos residuos juntos distinguen todos los pares del vocabulario de 16.384 tokens. La base supera el vocabulario, los módulos son coprimos y su producto supera el máximo código 611.315.262. La concatenación se proyecta a 640 canales y se suma a la entrada con una puerta sigmoide entrenable por canal.
- La memoria local, la copia y las coincidencias se reinician al pasar por EOS y excluyen el relleno. El tronco conserva la atención causal del control dentro de la fila. Sin historia de copia solo se usa el vocabulario. Se necesita el prefijo completo, sin caché KV. La pérdida calcula las probabilidades del objetivo y la exportación acumula la masa de cada token repetido.
- Datos `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`. El entrenador verifica SHA-256 del primer parquet y del tokenizador. Consume una vez las 500.000 filas en orden, entrada 0…999 y objetivo 1…1.000 de cada fila, sin mezclar, muestrear ni reponderar. 20.000 pasos de 25 filas con acumulación, autocast BF16, reducción de pérdida, pesos y estados FP32.
- Muon para las matrices de proyección con LR 0,010, decay 0,02 y momentum de 0,85 a 0,95 en 100 pasos. AdamW con β=(0,9, 0,96^0,25), LR 0,0035 y decay 0,1 en el embedding compartido, 0,006 en las tablas y 0,008 en los vectores y sesgos, estos dos últimos grupos sin decay. Recorte global a 1. WSD con 30 pasos de calentamiento y descenso lineal durante el último 45 % hasta el 3 % del pico. Por defecto se exportan los pesos de cada corte. La ablación opcional `--ema` exporta la media móvil, la conserva en el estado de reanudación y añade 5.904.589.520.000 FLOPs al plan completo. Su peso nuevo es `max(1/paso, 0.005)` en el perfil final.

## Presupuesto auditado

73.807.369 parámetros totales y hasta 69.614.153 activos por token al descontar las filas no consultadas de los pares. Para la cota se cuentan **todas** las filas en 6ND, todas las matrices de atención cuadradas y todos los pasos de ortogonalización. D = 500.000.000 predicciones, T = 1.000, S = 20.000 pasos. Los costes de evaluación van aparte.

| Componente | Cálculo | FLOPs |
|---|---|---:|
| Modelo completo con tablas, vocabulario compartido y proyecciones de copia | 6ND | 221.422.107.000.000.000 |
| QK y AV | 12 × 15 × 640 × T × D | 57.600.000.000.000.000 |
| Muon | 10a²(2b+a) por matriz de lados a ≤ b y actualización | 18.544.224.102.600.000 |
| Producto del puntero, máscaras y mezcla | (6 × 64 + 32) × T × D | 208.000.000.000.000 |
| Cuatro órdenes de coincidencia | 64 × T × D | 32.000.000.000.000 |
| Índices, puerta y AdamW de las tablas | (16 × 640 + 128) × D + 32 × 4.193.280 × S | 7.867.699.200.000 |
| **Total** | **99,27 % del límite** | **297.814.198.801.800.000** |

La convención matricial del proyecto deja fuera otras operaciones escalares del tronco y los optimizadores. La reserva hasta el techo es 2,19 × 10¹⁵, además de 1,258 × 10¹⁶ ya imputados a las tablas que en realidad se indexan. El coste por paso es constante según esta contabilidad.

| Corte | Paso | Tokens | FLOPs acumulados |
|---|---:|---:|---:|
| 10 % | 2.000 | 50 M | 29.781.419.880.180.000 |
| 25 % | 5.000 | 125 M | 74.453.549.700.450.000 |
| 50 % | 10.000 | 250 M | 148.907.099.400.900.000 |
| 75 % | 15.000 | 375 M | 223.360.649.101.350.000 |
| 100 % | 20.000 | 500 M | 297.814.198.801.800.000 |
