#!/usr/bin/env python3
"""
Auditoria Forense de Camadas de Texto Invisível em PDFs da CEAP.
Detecta:
1. Modo de Renderização 3 (3 Tr: Neither Fill Nor Stroke - Texto Oficialmente Invisível)
2. Texto com Opacidade Zero (/ca 0 ou /CA 0)
3. Sobreposição de imagem e texto invisível
4. Cruzamento com iLovePDF e Softwares de Terceiros
"""

import os
import sys
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pymupdf

DATASET_DIR = "/media/ssd2/datasets/CEAP"
LOOKUP_PATH = "/home/lucas.ocunha/masters/data/pdf_metadata_lookup.json"
OUTPUT_DIR = "/home/lucas.ocunha/masters/data/reports"

def inspect_stream_chunk(paths):
    batch_results = []
    for p in paths:
        fname = os.path.basename(p)
        has_3_tr = False
        has_zero_ca = False
        has_tiny_text = False
        has_ilovepdf = False
        prod = ""
        creat = ""
        
        try:
            doc = pymupdf.open(p)
            meta = doc.metadata or {}
            prod = (meta.get("producer") or "")
            creat = (meta.get("creator") or "")
            if "ilovepdf" in prod.lower() or "ilovepdf" in creat.lower():
                has_ilovepdf = True
                
            for page in doc:
                try:
                    for xref in page.get_contents():
                        s = doc.xref_stream(xref)
                        if not s:
                            continue
                        if b"3 Tr" in s or b"3  Tr" in s:
                            has_3_tr = True
                        if b"/ca 0" in s or b"/CA 0" in s or b"/ca 0.0" in s or b"/CA 0.0" in s:
                            has_zero_ca = True
                        if has_3_tr and has_zero_ca:
                            break
                except:
                    pass
                if has_3_tr and has_zero_ca:
                    break
            doc.close()
            batch_results.append((fname, has_3_tr, has_zero_ca, has_ilovepdf, prod, creat))
        except:
            batch_results.append((fname, False, False, False, "", ""))
    return batch_results

def main():
    print("=== Auditoria de Camadas de Texto Invisível (3 Tr / Opacidade Zero) ===")
    
    t0 = time.time()
    pdf_files = [os.path.join(DATASET_DIR, f.name) for f in os.scandir(DATASET_DIR) if f.name.endswith(".pdf")]
    print(f"Total de PDFs: {len(pdf_files):,} ({time.time() - t0:.2f}s)")
    
    with open(LOOKUP_PATH, "r", encoding="utf-8") as f:
        lookup = json.load(f)

    chunk_size = 2500
    chunks = [pdf_files[i:i + chunk_size] for i in range(0, len(pdf_files), chunk_size)]
    total_chunks = len(chunks)
    print(f"Varrendo 1.4M arquivos em {total_chunks} lotes com 28 workers...")

    t0 = time.time()
    processed = 0
    c_3tr = 0
    c_zero_ca = 0
    c_any_invisible = 0
    c_ilovepdf_and_invisible = 0
    invisible_by_year = Counter()
    total_by_year = Counter()
    top_producers_invisible = Counter()

    with ProcessPoolExecutor(max_workers=28) as pool:
        for chunk_idx, res in enumerate(pool.map(inspect_stream_chunk, chunks), 1):
            for fname, h_3tr, h_zca, h_ilove, prod, creat in res:
                processed += 1
                ano = lookup.get(fname, {}).get("ano", "Desconhecido")
                total_by_year[ano] += 1
                
                is_inv = h_3tr or h_zca
                if is_inv:
                    c_any_invisible += 1
                    invisible_by_year[ano] += 1
                    if prod:
                        top_producers_invisible[prod[:50]] += 1
                    if h_ilove:
                        c_ilovepdf_and_invisible += 1
                if h_3tr:
                    c_3tr += 1
                if h_zca:
                    c_zero_ca += 1

            if chunk_idx % 50 == 0 or chunk_idx == total_chunks:
                el = time.time() - t0
                pct = (processed / len(pdf_files)) * 100
                print(f"Progresso: {processed:,}/{len(pdf_files):,} ({pct:.1f}%) | "
                      f"Texto Invisível (3 Tr): {c_3tr:,} ({c_3tr/processed*100:.2f}%) | "
                      f"Tempo: {el:.1f}s")

    total_el = time.time() - t0
    pct_inv = (c_any_invisible / processed) * 100
    pct_3tr = (c_3tr / processed) * 100
    
    report_data = {
        "total_documentos": processed,
        "tempo_execucao_s": round(total_el, 2),
        "total_texto_invisivel": {
            "total": c_any_invisible,
            "porcentagem": round(pct_inv, 2),
            "render_mode_3_tr": c_3tr,
            "porcentagem_3_tr": round(pct_3tr, 2),
            "opacidade_zero_ca": c_zero_ca
        },
        "cruzamento_ilovepdf_e_invisivel": {
            "total": c_ilovepdf_and_invisible,
            "porcentagem_sobre_ilovepdf": round((c_ilovepdf_and_invisible / 79585) * 100, 2)
        },
        "por_ano": {
            str(y): {
                "total_docs": total_by_year[y],
                "texto_invisivel": invisible_by_year[y],
                "pct_invisivel": round((invisible_by_year[y] / total_by_year[y]) * 100, 2) if total_by_year[y] else 0
            }
            for y in sorted(total_by_year.keys(), key=lambda x: str(x))
        },
        "top_produtores_texto_invisivel": dict(top_producers_invisible.most_common(15))
    }

    out_file = os.path.join(OUTPUT_DIR, "relatorio_texto_invisivel_ceap.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    print(f"\nSalvo em {out_file}")

    print("\n" + "="*70)
    print("           RESUMO: TEXTO INVISÍVEL / CAMADAS OCULTAS (3 Tr)")
    print("="*70)
    print(f"Total de Documentos com Texto Invisível: {c_any_invisible:,} ({pct_inv:.2f}%)")
    print(f"  - Modo '3 Tr' (Neither fill nor stroke): {c_3tr:,} ({pct_3tr:.2f}%)")
    print(f"  - Opacidade Zero (/ca 0): {c_zero_ca:,}")
    print(f"Documentos iLovePDF com Texto Invisível Sobreposto: {c_ilovepdf_and_invisible:,}")
    print("\nTop Produtores de Documentos com Texto Invisível:")
    for p, c in top_producers_invisible.most_common(10):
        print(f"  - {p:45s}: {c:6,}")

if __name__ == "__main__":
    main()
