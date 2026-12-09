from __future__ import annotations

# la función recibe una lista de tokens (nuestro texto preprocesado) y un int que es el tamaño del shingle

def word_shingles(tokens: list[str], k: int = 5) -> set[tuple[str, ...]]:
    if k < 1:
        raise ValueError("k debe ser al menos 1")

    # si hubiese menos tokens que el tamaño k solo devuelve un set vacio (caso extremo)
    if len(tokens) < k:
        return set()

    # range(len(tokens) - k + 1) : cuantos shingles, haremos = n-k+1
    # tokens[start : start + k]  : crea un shingle
        # start esta en el rango y es el inicio de un shingle
        # y es hasta start + k
    return {tuple(tokens[start : start + k]) for start in range(len(tokens) - k + 1)}
