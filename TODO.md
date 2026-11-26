# To-do del proyecto

## Avance

- [x] Cargar y perfilar las versiones `original` y `bydate` de 20 Newsgroups.
- [x] Definir preprocesamiento inicial y shingles de cinco palabras.
- [x] Construir el baseline exacto de Jaccard para umbrales positivos.
- [x] Implementar una primera versión de MinHash.
- [x] Validar MinHash en 48 combinaciones sintéticas (1.000 semillas cada una),
      con uniones de 10 a 500 elementos, Jaccard 0,2/0,5/0,8 y firmas de
      32/64/128/256.
- [x] Revisar la familia de hashes: conservarla como aproximación práctica;
      documentar que no tiene garantía formal de min-wise independence.
- [x] Hacer un piloto MinHash en pares reales del baseline: 40 pares por versión,
      30 semillas y firmas de 32 a 256 posiciones.
- [x] Implementar SuperMinHash Algoritmo 4 con una interfaz compatible con
      MinHash y pruebas unitarias básicas.
- [x] Comprobación sintética inicial: 2.000 semillas, Jaccard 0,5, unión 30,
      m=64; varianza SuperMinHash/MinHash = 0,491.
- [x] Comparar precisión de MinHash y SuperMinHash en 48 casos sintéticos
      compartidos, con 1.000 semillas por caso.
- [x] Comparar precisión y tiempo en las mismas muestras reales: 40 pares por
      versión, 30 semillas y 3 repeticiones de tiempo por tamaño de firma.
- [ ] Preparar la presentación de avance (máximo 8 minutos) con resultados.

## Entrega final

- [ ] Implementar LSH por bandas y calibrar sus parámetros.
- [ ] Evaluar calidad, tiempo, memoria y escalabilidad del pipeline.
- [ ] Ampliar la comparación real MinHash/SuperMinHash y documentar variabilidad
      en muestras más grandes.
- [ ] Realizar análisis crítico y completar informe y repositorio.

## Cambio de alcance

- FracMinHash queda excluido por retroalimentación de la profesora.
- Prioridad: resemblance/Jaccard con MinHash y SuperMinHash; LSH se evalúa en
  la entrega final.
