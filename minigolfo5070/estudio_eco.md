# Eco · evidencia previa al entrenamiento de 500 M

## Qué sugieren los envíos

Consulta de la [clasificación](https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/LEADERBOARD.md) y las PR públicas hasta la #87, entre el 29 y el 30 de diciembre de 2026. La tabla reúne **BPB ponderado declarado** en el examen v1.2, redondeado a cuatro decimales. Las PR abiertas no implican verificación del equipo. Las cifras de #86 y #87 se recalcularon desde los cinco JSON de sus envíos. El leaderboard por autor puede omitir variantes que sí están en las PR. La convención de FLOPs tampoco es idéntica en todos los envíos.

| Modelo | 10 % | 25 % | 50 % | 75 % | 100 % |
|---|---:|---:|---:|---:|---:|
| [GPT-98M](../baseline/README.md) | 1,8543 | 1,4128 | 1,2650 | 1,1976 | 1,1688 |
| [Qwen3 Muon #69](https://github.com/cervanteslabs/parametro-golfo/pull/69) | 1,4501 | 1,2996 | 1,2245 | 1,1594 | 1,0955 |
| Qwen3 NorMuon, local RTX 5080 | 1,4492 | 1,3017 | 1,2259 | 1,1588 | 1,0955 |
| Qwen3 copia, local RTX 5080 | 1,3910 | 1,2621 | 1,1954 | 1,1351 | 1,0771 |
| [NorMuon V4 #67](https://github.com/cervanteslabs/parametro-golfo/pull/67) | 1,4392 | 1,2894 | 1,2148 | 1,1480 | 1,0830 |
| [Cauce Libre #44](https://github.com/cervanteslabs/parametro-golfo/pull/44) | 1,3438 | 1,2463 | 1,1930 | 1,1243 | 1,0461 |
| [Cauce Léxico #48](https://github.com/cervanteslabs/parametro-golfo/pull/48) | 1,2555 | 1,1695 | 1,1255 | 1,0866 | 1,0387 |
| [Cauce Expertos #52](https://github.com/cervanteslabs/parametro-golfo/pull/52) | 1,2587 | 1,1718 | 1,1261 | 1,0868 | 1,0376 |
| [Expertos SOAP #85](https://github.com/cervanteslabs/parametro-golfo/pull/85) | 1,2598 | 1,1714 | 1,1201 | 1,0797 | 1,0357 |
| [Brétema #75](https://github.com/cervanteslabs/parametro-golfo/pull/75) | 1,2989 | 1,1933 | 1,1397 | 1,1013 | 1,0610 |
| [Brétema v2.1 #77](https://github.com/cervanteslabs/parametro-golfo/pull/77) | 1,2917 | 1,1861 | 1,1332 | 1,0962 | 1,0568 |
| [Loop-copy #72](https://github.com/cervanteslabs/parametro-golfo/pull/72) | 1,3028 | 1,2109 | 1,1632 | 1,1202 | 1,0677 |
| [Loop rotado #86](https://github.com/cervanteslabs/parametro-golfo/pull/86) | 1,4446 | 1,3346 | 1,2725 | 1,1999 | 1,0834 |
| [Loop rotado + copia #87](https://github.com/cervanteslabs/parametro-golfo/pull/87) | 1,3579 | 1,2705 | 1,2205 | 1,1538 | 1,0584 |
| [Tramontana #81](https://github.com/cervanteslabs/parametro-golfo/pull/81) | 1,2376 | 1,1461 | 1,0950 | 1,0723 | 1,0289 |
| [Pícaro #82](https://github.com/cervanteslabs/parametro-golfo/pull/82) | 1,2365 | 1,1438 | 1,0920 | 1,0700 | 1,0256 |

La referencia directa es **1,0771477** con semilla 101, código de copia `6879dd7`, 500 M de tokens. Frente a 1,0954813 con la misma receta y sin puntero, la diferencia fue −0,01833 y se mantuvo el signo en todas las lenguas y cortes. El cambio aislado de optimizador a NorMuon dio 1,0955493. En #67 también cambian el lote de 128 a 64, los LR y el calendario. Su resultado sobre GPT no justifica cambiar el optimizador del control Qwen3.

### Hipótesis en orden de prioridad

1. **Mejorar la copia con el contexto exacto.** [Merity et al.](https://arxiv.org/abs/1609.07843) y [See et al.](https://arxiv.org/abs/1704.04368) motivan mezclar vocabulario y copia. [Olsson et al.](https://arxiv.org/abs/2209.11895) describen cabezas que completan secuencias ya vistas. Brétema y Tramontana añaden una tercera distribución de continuación. Aquí basta con sesgar el puntero existente hacia posiciones que siguen al sufijo actual y ajustar su puerta, ocho escalares en total. El mayor riesgo es duplicar evidencia que ya aprende el tronco.
2. **Hacer más actualizaciones por token.** En #44, la salida independiente, la mezcla de entrada, XSA, las puertas y la receta cambian juntas frente a [Cauce #37](https://github.com/cervanteslabs/parametro-golfo/pull/37). #44 da 1,04626 ± 0,00014 en tres semillas. #48 pasa de 50 a 25 filas, usa una tabla de pares, multiplica la puntuación del puntero por 1,65, reduce el MLP, cambia tasas y exporta EMA. Su ventaja de 0,0883 a 50 M se reduce a 0,0074 a 500 M. La media móvil afecta especialmente a los cortes durante la meseta. Mantenemos [WSD](https://arxiv.org/abs/2410.05192), probamos el [promedio de pesos](https://arxiv.org/abs/2602.03702) y ajustamos β₂ por la [vida media en tokens](https://arxiv.org/abs/2507.07101) en el plan completo. Lote, calendario, LR y EMA constituyen un paquete.
3. **Aportar memoria de entrada.** [Engram](https://arxiv.org/abs/2601.07372) estudia búsquedas de n-gramas. En #75 → #77 se conserva la inicialización de 91,33 M de parámetros y mejora cada lengua en cada corte. La diferencia incluye tamaño, proyección y puertas de la memoria. #72 usa 499,2 M de tokens y combina el bucle, la copia, una tabla, mezcla de entrada y [atención con puertas](https://arxiv.org/abs/2505.06708). #86 → #87 añade tres componentes léxicos a la vez y cambia ligeramente los pasos (20.727 → 20.664, lote 24). No permite atribuir los 0,0250 a la tabla. Probamos los pares manteniendo fijo el resto.
4. **Dejar otros cambios para otra comparación.** #52 cambia el ancho y el enrutamiento, gana solo al final y pierde en GL frente a #48. #85 conserva la arquitectura de #52, pero cambia el algoritmo de matrices, su partición y varias tasas. Su ventaja de 0,0019 con [SOAP](https://arxiv.org/abs/2409.11321) no compensa aquí el riesgo de memoria e implementación. #81 usa 16 capas, GQA 10/5, xIELU, convolución, conexiones de salto, memoria, tres ramas de salida, NorMuon y lote 32. #82 aísla mejor una rampa conjunta de idioma y dominio, gana 0,0033 en el agregado y cede 0,0060 en ES. Mantenemos uniforme la pérdida para estudiar la copia y el lote.

Las referencias identifican ideas y resultados de sus autores. La implementación se hizo sobre el código local Apache-2.0, sin importar código ni pesos de competidores. Se mantienen las [atribuciones de los datos](../README.md#licencia-y-contribuciones).

## Protocolo local

Las mismas primeras 2.048 filas en cada prueba, 2.048.000 objetivos, sin barajar. Reservamos las filas de índices 4.096 a 4.351 (desde cero), siempre posteriores al prefijo local. Son 182 ES, 24 CA, 27 GL y 23 EU. Se usan exclusivamente para comparar estas pruebas reducidas. En la ejecución de 500 M entrarán una vez en su posición oficial, como el resto del corpus. El examen queda fuera de las decisiones.

Entrenamiento FP32 en una Radeon RX 7600, Windows, Python 3.12 y DirectML con PyTorch 2.4.1. Cuatro bloques, ancho 192, GQA 6/2 de 32, SwiGLU 512, copia de 64 y contexto 1.000. En las pruebas de pares usamos dos tablas de 32.749 y 32.719 filas por 16 canales. Se comprobó que DirectML redondea ciertos productos de enteros al construir índices de más de 24 bits. La ruta DirectML calcula solo los índices de pares en CPU y los devuelve a la GPU. Tras el cambio, sobre dos filas aleatorias de 1.000 posiciones con repeticiones insertadas, la entrada léxica y las cuatro máscaras de sufijos coincidieron con CPU y la diferencia de pérdida fue 4,77 × 10⁻⁷. DirectML avisa además de la ejecución de log-sigmoid en CPU. No se comparan tiempos entre pilotos, algunos compartieron GPU.

Para comparar recargamos los checkpoints HF con Transformers 4.57.6 en CPU FP32. La métrica es **entropía cruzada en nats por token**. Cada fila tiene 1.000 objetivos. La columna ponderada aplica 40/20/20/20 a los promedios por idioma y sigue estando en nats por token. Ninguna columna es BPB. Los pilotos se igualan por tokens y conservan el MLP. Eco usa 512 actualizaciones de 4 filas frente a 256 de 8 del control. La fracción de calentamiento local da 10 y 5 pasos respectivamente. En el plan de 500 M cambian el ancho del MLP, el lote, la duración relativa del calentamiento, la ventana del promedio y la escala. Los resultados pequeños no predicen directamente la magnitud ni el signo del cambio final.

### Qué aísla cada contraste

- `copia` → `sufijo` modifica solo los ocho coeficientes y las características exactas de la copia.
- `copia` → `eco-base --ema` modifica la receta conjunta de lote, tasas, β₂, rampa de momentum y promedio de pesos. `eco-base --ema` → `eco --ema` vuelve a aislar los sufijos.
- `--pares` añade la memoria, su proyección, puerta y grupo de AdamW. En el perfil reducido se mantienen el resto de parámetros e inicialización. La contabilidad conservadora final aplicada a los pilotos da 79,90 TFLOPs para copia, 80,03 para sufijo, 92,99 para sufijo con pares, 81,76 para Eco base, 81,90 para Eco y 94,87 para Eco con pares. Incluye la cota 6ND de todas las tablas. Con lecturas indexadas en lugar de su producto denso ficticio, Eco con pares rondaría 82,00 TFLOPs.
- La evaluación de los pesos vivos del último paso frente a la EMA usa exactamente la misma trayectoria. El piloto promedia con peso nuevo `max(1/paso, 0.1)` por la corta duración de la prueba.

### Diagnóstico en el control grande

Se congeló el control de copia anterior en el 75 % (375 M). La comparación usa 64 filas sucesivas desde el índice 409.600, fuera de su prefijo. En CPU, sumar en frío los sesgos iniciales pasó de 3,093166 a 3,149547 nats/token y mejoró una sola fila. Una explicación posible es que el control ya reconozca parte de esas continuaciones y los nuevos sesgos dupliquen la evidencia. Se hizo una prueba separada en DirectML, congelando todos los parámetros originales y ajustando únicamente los ocho coeficientes auxiliares con Adam en las primeras 128 filas, ya vistas por el control. En las mismas 64 filas futuras se obtuvieron 3,093169 sin sesgos, 3,149549 al añadirlos en frío y 3,091315 tras calibrar, con mejora en 36 de 64 frente al control. Los sesgos de puntuación quedaron en 0,012, 0,336, 0,746 y 0,434. La evidencia incremental aquí es débil. Esta sonda no guarda pesos y sus valores no inicializan Eco.

```bash
python minigolfo5070/diagnostico_sufijos.py RUTA_CONTROL_COPIA --datos RUTA_PARQUET --dispositivo directml
```

## Resultados locales

En las 32 primeras filas de validación, usando los cinco cortes locales con semilla 101, se observa que el efecto de los sufijos se reduce con el entrenamiento. Las tres últimas filas usan EMA. Cada perfil redondea el paso al corte más próximo.

| Variante | 10 % | 25 % | 50 % | 75 % | 100 % |
|---|---:|---:|---:|---:|---:|
| Copia | 6,8968 | 6,3227 | 5,8077 | 5,3718 | 5,1269 |
| Sufijo | 6,2533 | 5,7647 | 5,3870 | 5,1470 | 4,9475 |
| Eco base | 6,7167 | 6,1928 | 5,5868 | 5,2157 | 4,9780 |
| Eco | 6,0927 | 5,6263 | 5,2542 | 5,0298 | 4,8390 |
| Eco con pares | 6,0848 | 5,6121 | 5,2278 | 5,0000 | 4,8075 |

### Comparación principal en 256 filas

| Variante | Semilla | Media | ES | CA | GL | EU | Ponderada |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copia | 101 | 5,3211 | 5,2613 | 4,8015 | 5,7004 | 5,8917 | 5,3832 |
| Sufijo | 101 | 5,1956 | 5,1487 | 4,5731 | 5,5894 | 5,7534 | 5,2427 |
| Sufijo con pares | 101 | 5,1970 | 5,1433 | 4,5903 | 5,6004 | 5,7813 | 5,2517 |
| Eco base, EMA | 101 | 5,1743 | 5,1207 | 4,6613 | 5,5306 | 5,7157 | 5,2298 |
| Eco, EMA | 101 | 5,0767 | 5,0339 | 4,4703 | 5,4476 | 5,6124 | 5,1196 |
| Eco, último paso | 101 | 5,0729 | 5,0300 | 4,4662 | 5,4451 | 5,6090 | 5,1161 |
| Eco con pares, EMA | 101 | 5,0478 | 5,0020 | 4,4275 | 5,4210 | 5,6192 | 5,0943 |
| **Eco con pares, último paso** | **101** | **5,0440** | **4,9978** | **4,4236** | **5,4187** | **5,6164** | **5,0909** |
| Copia | 102 | 5,2950 | 5,2335 | 4,7617 | 5,6867 | 5,8784 | 5,3588 |
| Eco, EMA | 102 | 5,0832 | 5,0389 | 4,4667 | 5,4590 | 5,6357 | 5,1278 |
| Eco, último paso | 102 | 5,0793 | 5,0347 | 4,4626 | 5,4566 | 5,6330 | 5,1243 |
| Eco con pares, EMA | 102 | 5,0631 | 5,0159 | 4,4615 | 5,4441 | 5,6168 | 5,1108 |
| **Eco con pares, último paso** | **102** | **5,0594** | **5,0118** | **4,4569** | **5,4424** | **5,6147** | **5,1075** |

### Decisión

- Los sufijos mejoran la pérdida media en 0,1256 nats/token con la receta original (256 de 256 filas) y en 0,0976 con la nueva receta y EMA (252 de 256). La mejora decreciente y el diagnóstico de 375 M aconsejan cautela al extrapolar.
- Los pares solos sobre sufijo quedaron prácticamente empatados a lote 8 (+0,0014, 124 filas mejores). A lote 4 con las nuevas tasas y el nuevo calendario, añadir los pares a Eco con EMA redujo 0,0289 en 101 (230 filas mejores) y 0,0201 en 102. En 101 los pares empeoraron ligeramente EU respecto a Eco sin pares. La ventaja media se repite al medir los pesos del paso final.
- La EMA quedó por detrás de los pesos del último paso en 247 y 237 de las 256 filas con pares (−0,0038 y −0,0037 a favor del último paso). El promedio arrastra pesos de antes del final del descenso. Se conserva como opción de reproducción. La propuesta principal exporta los pesos de cada paso de corte sin promedio, con menor coste y estado.
- **Eco con pares** reduce la pérdida media frente al control de copia en 0,2772 y 0,2356 nats/token. Las dos semillas reducen también la media por cada lengua. El rango entre semillas de la variante seleccionada es 0,0154. Ambas usan los mismos datos, de modo que no constituyen una estimación de variabilidad entre corpus. La referencia de 1,0771477 BPB sigue pendiente de superar en la RTX.

### Verificación

Las pruebas cubren todos los prefijos de una secuencia repetitiva, reinicio de la copia en EOS, máscara de relleno, etiquetas ignoradas, gradientes, pérdida frente a logits, exportación HF, cálculo de Muon y del presupuesto y reanudación exacta en CPU con microlotes desiguales. Se compararon tensores del modelo, optimizadores y promedio. El tokenizador y el manifiesto oficial se verificaron. El evaluador pasó por los cinco cortes locales con `--dry-run` y `lm_eval` cargó los adaptadores con y sin pares usando FP32, `prefix_token_id=1` y `--limit 1` por idioma. Esta prueba solo comprueba la integración, no produce una puntuación válida.

Se comprobó la arquitectura completa en CPU con autocast BF16, 1.000 posiciones y todos los gradientes finitos. La pérdida de entrenamiento y la entropía cruzada sobre los logits completos coincidieron en 8,446026 al inicializar. En la RX 7600 se hicieron dos pasos de 25.000 tokens con microlote 2, pausa y reanudación intermedias, con y sin EMA. En la ejecución sin EMA se comprobó la igualdad exacta de los 177 tensores de parámetros al recargar el último checkpoint en CPU. En una fila nueva la diferencia entre pérdida de entrenamiento y logits fue inferior a 10⁻⁶ y se verificó la invariancia del prefijo de 50 tokens. Estos pasos usan calendario de prueba. No miden estabilidad de 20.000 pasos ni VRAM CUDA.

## Reproducción de las pruebas locales

Usa dos entornos de Python 3.12 en Windows. El de DirectML lleva `torch-directml==0.2.5.dev240914`, `numpy<2`, `pyarrow==20.0.0` y `transformers==4.57.6`. El de evaluación usa los [requisitos compartidos](requirements.txt) y PyTorch 2.8 para CPU. Ajusta las tres rutas de PowerShell y ejecuta desde la raíz. Cada ejecución comprueba el SHA-256 del primer parquet. Las dos opciones de exportación consumen los mismos gradientes. `--vivos` mide también los pesos de entrenamiento de `resume.pt` sin volver a entrenar.

```powershell
$dml = ".\resultados\local\dml\Scripts\python.exe"
$cpu = ".\.venv\Scripts\python.exe"
$pq = ".\resultados\local\train-00000-of-00004.parquet"
$comun = @("--perfil","qwen-local","--dispositivo","directml","--datos",$pq,"--microbatch","4")
foreach ($s in 101,102) {
    & $dml minigolfo5070/train.py @comun --semilla $s --variante copia --pasos 256 --salida "resultados/copia$s"
    & $dml minigolfo5070/train.py @comun --semilla $s --variante eco --pasos 512 --ema --salida "resultados/eco$s"
    & $dml minigolfo5070/train.py @comun --semilla $s --variante eco --pasos 512 --ema --pares --salida "resultados/pares$s"
    & $cpu minigolfo5070/validacion_local.py --datos $pq "resultados/copia$s" "resultados/eco$s" "resultados/pares$s"
    & $cpu minigolfo5070/validacion_local.py --datos $pq --vivos "resultados/eco$s" "resultados/pares$s"
}
& $dml minigolfo5070/train.py @comun --variante sufijo --pasos 256 --salida resultados/sufijo
& $dml minigolfo5070/train.py @comun --variante sufijo --pares --pasos 256 --salida resultados/sufijo-pares
& $dml minigolfo5070/train.py @comun --variante eco-base --ema --pasos 512 --salida resultados/base-eco
& $cpu minigolfo5070/validacion_local.py --datos $pq resultados/copia101 resultados/sufijo resultados/sufijo-pares resultados/base-eco resultados/eco101
foreach ($corte in "ck_010","ck_025","ck_050","ck_075","ck_100") {
    & $cpu minigolfo5070/validacion_local.py --datos $pq --filas 32 --corte $corte resultados/copia101 resultados/sufijo resultados/base-eco resultados/eco101 resultados/pares101
}
```

El control de 375 M solo es necesario para la sonda opcional. Para las demás pruebas y la ejecución de [Eco](ECO.md) basta con el parquet oficial. En la máquina de desarrollo se usaron rutas absolutas a los dos intérpretes y al parquet del checkout principal, con todas las salidas y la caché HF en este worktree. No se descargaron pesos de terceros ni se publicó ningún modelo.
