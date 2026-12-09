# Normalización mínima y común para los mensajes de 20 Newsgroups
from __future__ import annotations

import re
import unicodedata

# regular expression
HEADER_FIELD_RE = re.compile(r"^([a-z][a-z0-9_-]*):\s*")
COMMON_HEADER_NAMES = {
    "from",
    "subject",
    "newsgroups",
    "message-id",
    "date",
    "path",
    "organization",
    "lines",
    "xref",
}
WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

# Busca los headers de los archivos
def _looks_like_header_block(lines: list[str]) -> bool:
    # Recibe las lineas de headers hasta la primera linea en blanco, que es la separacion
    #
    # Este loop va checkeando si las lineas anteriores a la primera vacia cumplen con el formato clave:valor
    field_names = {
        match.group(1)
        for line in lines
        if (match := HEADER_FIELD_RE.match(line.strip())) is not None
    }

    # Si habian 2 o mas lineas que cumplan el formato clave:valor entonces eran headers y los eliminamos
    return len(field_names) >= 2 or bool(field_names & COMMON_HEADER_NAMES)

# Aqui ahora normalizamos solo el cuerpo del archivo
def normalize_text(text: str) -> str:

    # Normalizar a unicode para evitar problemas con caracteres que se puedan representar de 2 maneras distintas y a minuscula
    text = unicodedata.normalize("NFKC", text).casefold()

    # Es importante porque en Windows, Mac y Unix se escriben distintos los saltos de linea
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Aqui aprovechamos la normalizacion de los saltos de linea para separar por lineas el texto
    lines = text.split("\n")

    # Luego se usa la función definida antes para eliminar las cabeceras
    separator = next((i for i, line in enumerate(lines) if not line.strip()), None)
    if separator is not None and _looks_like_header_block(lines[:separator]):
        lines = lines[separator + 1 :]

    # Seguimos limpiando, ahora la firma que suele ir despues de "--"
    signature_start = next(
        (i for i, line in enumerate(lines) if line.strip() == "--"), None
    )
    if signature_start is not None:
        lines = lines[:signature_start]

    # Asi tenemos el join de todas las lineas normalizadas
    return " ".join(" ".join(lines).split())


def tokenize(text: str) -> list[str]:
    # Siguiendo lo definido arriba quitamos las coincidencias en WORD_RE  que son basicamente guiones bajos (queda la palabra separada) y exclamaciones
    return WORD_RE.findall(text)

# el main basicamente, normaliza y tokeniza la entrada, es lo que usan los demas modulos
def preprocess_to_tokens(text: str) -> list[str]:
    return tokenize(normalize_text(text))
