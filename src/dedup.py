"""Saneamento do dataset: integridade das imagens, atributos visuais e deduplicação (MD5 / dHash)."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def list_images(root: Path) -> pd.DataFrame:
    """Lista imagens em root/<classe>/*. Armazena caminho relativo POSIX para portabilidade."""
    root = Path(root).resolve()
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            rel = p.relative_to(root).as_posix()
            rows.append({
                "rel_path": rel,
                "path": str(p),
                "label": p.parent.name,
            })
    return pd.DataFrame(rows)


def check_image(path: str) -> dict:
    """Valida a imagem com PIL (verify + decode completo) e extrai metadados básicos de EDA."""
    try:
        with Image.open(path) as im:
            im.verify()  # detecta cabeçalhos/arquivos truncados
        with Image.open(path) as im:  # verify() invalida o objeto; reabrir e decodificar
            im.load()
            width, height, mode = im.width, im.height, im.mode
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)
            is_gray_rgb = bool(
                np.array_equal(arr[:, :, 0], arr[:, :, 1])
                and np.array_equal(arr[:, :, 1], arr[:, :, 2])
            )
            white_bg_frac = float((arr > 245).all(axis=2).mean())
            return {
                "ok": True,
                "width": width,
                "height": height,
                "mode": mode,
                "is_gray_rgb": is_gray_rgb,
                "white_bg_frac": round(white_bg_frac, 4),
                "error": "",
            }
    except Exception as e:  # noqa: BLE001 - qualquer falha de leitura invalida a imagem
        return {
            "ok": False,
            "width": None,
            "height": None,
            "mode": None,
            "is_gray_rgb": None,
            "white_bg_frac": None,
            "error": f"{type(e).__name__}: {e}",
        }


def md5_bytes(path: str, chunk: int = 1 << 20) -> str:
    """Calcula hash MD5 exato dos bytes do arquivo."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def dhash_64(path: str) -> str:
    """Calcula difference hash (dHash 64-bit em hexadecimal) para auditoria de near-duplicates."""
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    val = 0
    for i, b in enumerate(bits):
        if b:
            val |= 1 << i
    return f"{val:016x}"


def deduplicate(df: pd.DataFrame, key_col: str = "md5") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove duplicatas exatas segundo `key_col` (default: 'md5').

    - Intra-classe: mantém a primeira ocorrência (ordem de `rel_path`), descarta as demais.
    - Inter-classe (mesma chave em rótulos distintos): rótulo ambíguo => remove TODAS as ocorrências.

    Retorna `(df_limpo, df_removidos)` onde `df_removidos` inclui a coluna `reason`
    (`'intra_duplicate'` ou `'inter_conflict'`).
    """
    sort_col = "rel_path" if "rel_path" in df.columns else "path"
    df = df.sort_values(sort_col).reset_index(drop=True)
    removed: list[tuple[int, str]] = []
    keep_idx: list[int] = []
    groups: dict[str, list[int]] = defaultdict(list)

    for i, key in enumerate(df[key_col]):
        groups[key].append(i)

    for idxs in groups.values():
        labels = set(df.loc[idxs, "label"])
        if len(labels) > 1:
            removed.extend((i, "inter_conflict") for i in idxs)
        else:
            keep_idx.append(idxs[0])
            removed.extend((i, "intra_duplicate") for i in idxs[1:])

    clean = df.loc[sorted(keep_idx)].reset_index(drop=True)
    if removed:
        rem = df.loc[[i for i, _ in removed]].copy()
        rem["reason"] = [r for _, r in removed]
        rem = rem.reset_index(drop=True)
    else:
        rem = df.iloc[0:0].copy()
        rem["reason"] = pd.Series(dtype="object")
    return clean, rem
