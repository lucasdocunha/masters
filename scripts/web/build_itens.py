#!/usr/bin/env python3
"""Gera ``web/data/itens/`` (página "Campos das notas") a partir das predições GVQA.

    uv run python scripts/web/build_itens.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dados.config import PROCESSED_DIR
from dados.web.itens import gerar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, default=PROCESSED_DIR / "preds_ceap_reais")
    ap.add_argument("--destino", type=Path, default=ROOT / "web" / "data" / "itens")
    args = ap.parse_args()
    r = gerar(args.preds, args.destino)
    print(f"{r['notas']:,} notas, {r['bytes'] / 1e6:.1f} MB em {args.destino}")
    for nome in ("status", "motivos"):
        print(f"\n{nome}:")
        for k, v in r[nome].most_common():
            print(f"  {k:<26}{v:>7,}")


if __name__ == "__main__":
    main()
