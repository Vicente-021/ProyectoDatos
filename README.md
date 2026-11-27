# Tutorial para reproducir los experimentos

Este repositorio compara MinHash y SuperMinHash para estimar la similitud de
Jaccard entre conjuntos de shingles, usando datos sintéticos y documentos de
20 Newsgroups. Esta guía recorre los experimentos implementados, desde la
descarga de los datos hasta la generación de sus tablas de resultados.

> **Alcance actual:** todavía no está implementado LSH por bandas. Por tanto,
> este tutorial reproduce la evaluación de las firmas (precisión y tiempo), no
> un experimento end-to-end de detección de casi duplicados con LSH.

## 1. Requisitos y preparación

- Python 3.10 o posterior.
- No se requieren paquetes externos de Python; los scripts usan la biblioteca
  estándar.
- Conexión a Internet para descargar 20 Newsgroups si los archivos no están en
  caché.
- Ejecutar los comandos desde la raíz del repositorio.

Comprueba la versión:

```bash
python3 --version
```

Los experimentos usan semillas fijas para que las muestras y las secuencias
aleatorias sean reproducibles. Las entradas de 20 Newsgroups se descargan como
archivos comprimidos originales y se validan mediante SHA-256. Las fuentes son
[20 Newsgroups bydate](https://ndownloader.figshare.com/files/5975967) y
[20 Newsgroups original](https://people.csail.mit.edu/jrennie/20Newsgroups/20news-19997.tar.gz).
Los archivos se guardan en `data/raw/`, que está excluido de Git.

## 2. Cargar y revisar los datos

Este paso descarga ambas versiones, si hace falta, y muestra cuántos documentos
contiene cada una:

```bash
python3 src/loader.py --version both
```

El cargador conserva el texto sin preprocesar. Los perfiles siguientes son
opcionales; sirven para revisar el corpus y la representación antes de correr
los experimentos:

```bash
python3 src/profile_data.py
python3 src/profile_shingling.py --k 5
```

Los perfiles JSON se escriben en `data/profiles/`.

## 3. Generar el baseline exacto para 20 Newsgroups

El baseline calcula Jaccard exacto para los pares con shingles compartidos. Usa
un índice invertido y conserva exacta la decisión por umbral. Para un umbral
positivo, los pares sin shingles compartidos tienen Jaccard cero y no pueden
pertenecer al resultado.

```bash
python3 src/baseline.py \
  --version both \
  --k 5 \
  --thresholds 0.5 0.7 0.9
```

Se generan resúmenes JSON y listas CSV de pares en `data/baselines/`, por
versión y umbral. Este paso es necesario para la evaluación de MinHash en pares
reales.

## 4. Experimento sintético: MinHash

Se crean pares de conjuntos con Jaccard conocido y se compara la estimación de
MinHash con ese valor exacto. El siguiente comando reproduce el barrido usado
para contrastar MinHash y SuperMinHash: 4 tamaños de unión, 3 similitudes y 4
tamaños de firma, es decir, 48 casos con 1.000 repeticiones cada uno.

```bash
python3 src/validate_minhash.py \
  --trials 1000 \
  --union-sizes 10 50 200 500 \
  --jaccards 0.2 0.5 0.8 \
  --signature-sizes 32 64 128 256 \
  --seed 2026 \
  --output data/minhash_validation/expanded_union_sweep.csv
```

Se generan:

- `data/minhash_validation/expanded_union_sweep.csv`: métricas por caso.
- `data/minhash_validation/expanded_union_sweep.json`: configuración de la
  ejecución.

Entre las columnas están el Jaccard exacto, promedio estimado, sesgo, varianza
empírica, varianza teórica, razón de varianzas y error cuadrático medio.

## 5. Experimento sintético: SuperMinHash frente a MinHash

Este paso lee el CSV del experimento anterior y corre SuperMinHash sobre los
mismos casos con 1.000 semillas. Así se pueden contrastar las varianzas usando
los mismos tamaños de unión, similitudes y firmas:

```bash
python3 src/validate_superminhash.py \
  --minhash-results data/minhash_validation/expanded_union_sweep.csv \
  --trials 1000 \
  --seed 2026 \
  --output data/minhash_validation/minhash_vs_superminhash.csv
```

Se generan `minhash_vs_superminhash.csv` y `minhash_vs_superminhash.json`.
El resumen informa, entre otras cosas, la razón de varianza empírica
SuperMinHash/MinHash y la comparación con el factor teórico de Ertl.

La implementación de MinHash deriva permutaciones pseudoaleatorias de 64 bits
con una semilla fija. Es una aproximación práctica a hashes min-wise
independientes, no una garantía formal de independencia; la validación es
empírica.

## 6. Experimentos con pares reales

### 6.1 Evaluar MinHash en pares reales

El script toma pares del baseline estratificados por Jaccard (0,5–0,7,
0,7–0,9 y 0,9–1,0) y añade pares aleatorios con Jaccard menor que 0,5. Por
defecto toma hasta 10 pares por estrato positivo y 10 pares aleatorios para
cada versión; evalúa firmas de 32, 64, 128 y 256 posiciones en 30 semillas.

```bash
python3 src/validate_minhash_real.py \
  --versions bydate original \
  --pairs-per-band 10 \
  --random-pairs 10 \
  --trials 30 \
  --k 5 \
  --signature-sizes 32 64 128 256 \
  --seed 2026
```

La ejecución necesita los CSV del baseline de la sección 3. Produce:

- `data/minhash_validation/real_pairs_summary.json`, que incluye la muestra de
  pares usada.
- `data/minhash_validation/real_pairs_measurements.csv`, con resultados por
  par, tamaño de firma y versión.

### 6.2 Comparar MinHash y SuperMinHash con los mismos pares reales

Este experimento usa la muestra guardada en
`real_pairs_summary.json`. Compara ambos algoritmos con las mismas muestras,
semillas y tamaños de firma. También mide el tiempo de construcción de firmas
sobre shingles ya calculados; **no** incluye descarga, preprocesamiento ni
selección de pares.

```bash
python3 src/compare_sketches_real.py \
  --versions bydate original \
  --k 5 \
  --trials 30 \
  --timing-repeats 3 \
  --signature-sizes 32 64 128 256 \
  --seed 2026
```

La salida se guarda en:

- `data/minhash_validation/real_sketch_comparison.json`: resumen de precisión
  y tiempo.
- `data/minhash_validation/real_sketch_pair_measurements.csv`: errores por
  par.
- `data/minhash_validation/real_sketch_runtime.csv`: tiempos por repetición.

El resumen incluye sesgo, error absoluto medio (MAE), raíz del error cuadrático
medio (RMSE), varianza entre semillas y milisegundos por documento. El tiempo
es específico de esta implementación y máquina; no es una medición del
pipeline completo.

## 7. Ejecutar las pruebas unitarias

Para verificar carga, preprocesamiento, shingles, baseline y firmas:

```bash
python3 -m unittest discover -s tests -v
```

## 8. Reproducir todo en orden

Desde la raíz del repositorio, el orden completo es:

```bash
python3 src/loader.py --version both
python3 src/profile_data.py
python3 src/profile_shingling.py --k 5

python3 src/baseline.py \
  --version both --k 5 --thresholds 0.5 0.7 0.9

python3 src/validate_minhash.py \
  --trials 1000 \
  --union-sizes 10 50 200 500 \
  --jaccards 0.2 0.5 0.8 \
  --signature-sizes 32 64 128 256 \
  --seed 2026 \
  --output data/minhash_validation/expanded_union_sweep.csv

python3 src/validate_superminhash.py \
  --minhash-results data/minhash_validation/expanded_union_sweep.csv \
  --trials 1000 --seed 2026 \
  --output data/minhash_validation/minhash_vs_superminhash.csv

python3 src/validate_minhash_real.py \
  --versions bydate original --pairs-per-band 10 --random-pairs 10 \
  --trials 30 --k 5 --signature-sizes 32 64 128 256 --seed 2026

python3 src/compare_sketches_real.py \
  --versions bydate original --k 5 --trials 30 --timing-repeats 3 \
  --signature-sizes 32 64 128 256 --seed 2026

python3 -m unittest discover -s tests -v
```

Los scripts escriben en las rutas indicadas y pueden sobrescribir resultados
anteriores. Para conservar una ejecución, copia primero sus archivos o usa las
opciones `--output` / `--output-dir` de cada script para elegir otra ruta.

## 9. Interpretar y consultar resultados

- **Sesgo:** diferencia entre la estimación promedio y el Jaccard exacto.
- **Varianza:** dispersión de las estimaciones entre semillas; menor varianza
  implica estimaciones más estables.
- **MAE:** error absoluto medio frente al Jaccard exacto.
- **RMSE:** raíz del error cuadrático medio; penaliza más los errores grandes.
- **Tiempo:** reporta el costo de esta implementación en la máquina usada; no
  debe interpretarse como una comparación universal de velocidad.

Los CSV contienen resultados detallados para análisis adicional. Los JSON
registran resúmenes y parámetros del experimento. Las muestras reales son
limitadas y estratificadas, por lo que sus resultados son evidencia empírica,
no una garantía para cualquier corpus. Las semillas hacen reproducibles las
muestras y estimaciones; las mediciones de tiempo pueden variar entre máquinas
y ejecuciones.

## 10. Implementación y material relacionado

- `src/minhash.py`: firma MinHash y estimador de Jaccard.
- `src/superminhash.py`: SuperMinHash, Algoritmo 4 de Ertl (2017).
- `src/validate_minhash.py`, `src/validate_superminhash.py`: pruebas sintéticas.
- `src/validate_minhash_real.py`, `src/compare_sketches_real.py`: pruebas con
  documentos reales.
- `src/preprocessing.py`, `src/shingling.py`: normalización y shingles.
- `src/baseline.py`: baseline exacto por índice invertido.
- `TODO.md`: trabajo implementado y tareas pendientes.
- `SuperMinHash2017.pdf`: paper recomendado por la profesora.
- `presentacion_superminhash/`: presentación del paper, guion/ejemplo y fuentes.
- `presentacion/` y `presentacion_avance/`: presentaciones del proyecto.

El trabajo implementa actualmente resemblance/Jaccard con MinHash y
SuperMinHash. FracMinHash quedó fuera del alcance y la integración con LSH por
bandas está pendiente, tal como se detalla en `TODO.md`.
