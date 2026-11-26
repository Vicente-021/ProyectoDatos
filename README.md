# Detección de documentos casi duplicados

Proyecto de Análisis de Grandes Volúmenes de Datos. Compara firmas MinHash y
SuperMinHash con LSH para detectar documentos casi duplicados. El corpus
seleccionado es 20 Newsgroups.

## Estado actual

- Carga de las versiones `bydate` y `original` de 20 Newsgroups.
- Perfil de datos y detección descriptiva de copias exactas.
- Normalización mínima, tokenización y generación de shingles de palabras.
- Baseline exacto de Jaccard por umbral, con índice invertido de shingles y
  validación contra fuerza bruta en un subconjunto.
- MinHash clásico con tamaño de firma y semilla configurables.
- SuperMinHash (Algoritmo 4 de Ertl, 2017) con corte temprano.
- Lista de tareas del proyecto en `TODO.md`.
- Pruebas unitarias para carga, normalización, shingles y ambos sketches.
- Comparación preliminar de precisión y tiempo en datos sintéticos y en una
  muestra real de ambas versiones.
- LSH por bandas y evaluación end-to-end pendientes.

## Requisitos

Python 3.10 o posterior. El cargador y los scripts actuales usan solo la
biblioteca estándar; no hace falta instalar paquetes de Python.

## Ejecutar

Desde la raíz del repositorio:

```bash
# Descargar y resumir ambas versiones (o usar archivos ya guardados en data/raw)
python3 src/loader.py --version both

# Perfil descriptivo de ambas versiones
python3 src/profile_data.py

# Aplicar la limpieza actual y medir shingles de cinco palabras
python3 src/profile_shingling.py --k 5

# Crear pares ground truth exactos para ambas versiones y varios umbrales
python3 src/baseline.py --version both --k 5 --thresholds 0.5 0.7 0.9

# Validar sesgo y varianza de MinHash en conjuntos sintéticos
python3 src/validate_minhash.py --trials 1000

# Validar MinHash en pares reales del baseline (puede tardar varios minutos)
python3 src/validate_minhash_real.py --versions bydate original

# Comparar precisión MinHash/SuperMinHash en los mismos casos sintéticos
python3 src/validate_superminhash.py --trials 1000

# Comparar ambas firmas en pares reales y medir tiempo de construcción
python3 src/compare_sketches_real.py --versions bydate original

# Ejecutar las pruebas
python3 -m unittest discover -s tests -v
```

Los cargadores descargan automáticamente los archivos desde las fuentes
indicadas en el código. Los archivos originales se guardan en `data/raw/` y no
se incluyen en Git; así se evita duplicar en el repositorio los mensajes del
corpus.

Los perfiles generados se guardan en `data/profiles/`.
El baseline escribe sus conteos y pares exactos (CSV) en `data/baselines/`.
Solo se enumeran pares que comparten al menos un shingle; para umbrales
positivos esto es exacto, porque un par sin intersección tiene Jaccard cero.

## MinHash

`src/minhash.py` expone `MinHash(num_perm=128, seed=1).signature(shingles)` y
`estimate_jaccard(signature_a, signature_b)`. Usa fingerprints estables de 64
bits y una permutación pseudoaleatoria por posición, construida con parámetros
afines y SplitMix64. Es una aproximación práctica a permutaciones min-wise
independientes, no una garantía teórica de min-wise independence.

`src/validate_minhash.py` compara las estimaciones con Jaccard exacto en 48
combinaciones: uniones de 10, 50, 200 y 500 elementos; Jaccard 0,2, 0,5 y 0,8;
y firmas de 32, 64, 128 y 256 posiciones. Con 1.000 repeticiones por caso, el
sesgo absoluto máximo fue 0,005 y la razón entre varianza observada y teórica
estuvo entre 0,920 y 1,101. No aparece una desviación sistemática en esta
muestra, pero el hash pseudoaleatorio no tiene una garantía formal de
min-wise independence.

El piloto con pares reales del baseline usó 40 pares por versión y 30 semillas;
el sesgo medio estuvo entre -0,0041 y -0,0003 y el error disminuyó al aumentar
el tamaño de firma. Ambos experimentos son evidencia empírica, no una prueba
formal. Los resultados están en `data/minhash_validation/`.

`src/validate_minhash_real.py` toma pares positivos de los CSV del baseline,
agrega pares aleatorios con Jaccard menor que 0,5 y compara las estimaciones
para distintos tamaños de firma y semillas.

## SuperMinHash

`src/superminhash.py` implementa la firma con Fisher--Yates parcial,
inicialización diferida de la permutación y corte temprano mediante histograma.
Usa la misma interfaz `signature(shingles)` y el estimador compartido en
`src/sketch.py`. En 48 casos sintéticos compartidos y 1.000 semillas por caso,
la razón de varianzas empíricas SuperMinHash/MinHash estuvo entre 0,437 y 0,982.
Para uniones menores que el tamaño de firma, su promedio fue 0,50; la ventaja se
redujo cuando la unión superó ampliamente la firma. El resultado concuerda con
la tendencia del paper. Resultados sintéticos:
`data/minhash_validation/minhash_vs_superminhash.csv`.

La comparación real usa 40 pares por versión (positivos estratificados por
Jaccard y pares aleatorios bajo 0,5), 30 semillas y tamaños de firma 32, 64,
128 y 256. El tiempo mide solo la construcción de firmas sobre los shingles
precalculados, en 79 documentos `bydate` y 80 `original`, con tres repeticiones.
SuperMinHash tuvo menor varianza en la muestra; la MAE no mejoró en todos los
casos. Los tiempos y errores están en `data/minhash_validation/real_sketch_*`.

## Limpieza y shingles actuales

- Normalización Unicode NFKC, conversión a minúsculas y unificación de espacios.
- Eliminación heurística de cabeceras de correo reconocibles y de la firma
  posterior a una línea `--`.
- Se conserva el contenido citado; no se eliminan palabras comunes ni se aplica
  stemming.
- Los tokens son secuencias Unicode alfanuméricas; los números se conservan.
- Cada shingle es una ventana deslizante de cinco palabras y los shingles de un
  documento se almacenan como un conjunto.

Esta política es inicial y puede cambiarse antes de fijar los experimentos.

## Material del proyecto y del paper

- `presentacion/`: propuesta del proyecto en Beamer y PDF.
- `presentacion_superminhash/`: presentación del paper, PDF con notas, ejemplo
  detallado del algoritmo, figuras y fuentes LaTeX.
- `SuperMinHash2017.pdf`: paper recomendado por la profesora.
- `ProyectoSemestral_2026.pdf`: instrucciones del proyecto.
- `propuesta.txt`: propuesta aprobada.

Las presentaciones Beamer pueden recompilarse con `make` dentro de sus
respectivas carpetas, teniendo instalados los paquetes LaTeX requeridos.
