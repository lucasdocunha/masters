#!/usr/bin/env python3
"""
Importa documentos com similaridade ArcFace >= 0.95 ao centroide de NF-e/DANFE
como anotados no CEAP:
1. Calcula centroide NF-e no espaço métrico 128-D (ArcFace).
2. Filtra documentos com similaridade cosseno >= 0.95 (62.306 documentos).
3. Preserva anotações existentes (ex: não sobrescreve se houver outra classe manual).
4. Adiciona os 42.562 documentos não mapeados como 'nfe' em annotations_history.json.
5. Sincroniza a tabela 'documento' do PostgreSQL com classe_predita='nfe' e status='baixado'.
6. Salva log de auditoria detalhado em data/reports/importacao_nfe_arcface_95.json.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path
from collections import Counter
import numpy as np
import psycopg

BASE_DIR = Path("/home/lucas.ocunha/masters")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
REPORTS_DIR = DATA_DIR / "reports"
HISTORY_FILE = MODELS_DIR / "annotations_history.json"
HISTORY_BACKUP = MODELS_DIR / "annotations_history.json.bak_pre_arcface95"
EMBS_FILE = DATA_DIR / "latent_vectors_metric_learned_128d.npy"
META_FILE = DATA_DIR / "latent_vectors_full_metadata.json"
YEAR_FILE = DATA_DIR / "pdf_to_year.json"
DB_URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ceap")
AUDIT_REPORT = REPORTS_DIR / "importacao_nfe_arcface_95.json"


def main():
    t0 = time.time()
    print("=" * 76)
    print(" IMPORTAÇÃO DE NF-E / DANFE VIA ARCFACE (SIMILARIDADE >= 0.95)")
    print("=" * 76)

    # 1. Carregar histórico atual
    print(f"\n1. Carregando histórico de anotações: {HISTORY_FILE.name}...")
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)
    
    prev_total = len(history)
    prev_nfe = sum(1 for v in history.values() if v == "nfe")
    norm_hist = {k.replace(".pdf", ""): v for k, v in history.items()}
    print(f"   • Total de anotações atuais : {prev_total:,}")
    print(f"   • Total de NF-e atuais       : {prev_nfe:,}")

    # Backup de segurança
    if not HISTORY_BACKUP.exists():
        shutil.copyfile(HISTORY_FILE, HISTORY_BACKUP)
        print(f"   ✓ Backup criado: {HISTORY_BACKUP.name}")
    else:
        print(f"   • Backup já existe: {HISTORY_BACKUP.name}")

    # 2. Carregar metadados do espaço latente e vetores
    print(f"\n2. Carregando espaço vetorial ArcFace 128-D...")
    with open(META_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    
    doc_names = [d["doc_name"].replace(".pdf", "") for d in meta["documents"]]
    total_docs = len(doc_names)
    print(f"   • Documentos indexados: {total_docs:,}")

    # Identificar sementes de NF-e no espaço
    nfe_idx = [i for i, name in enumerate(doc_names) if norm_hist.get(name) == "nfe"]
    print(f"   • Sementes NF-e encontradas no espaço: {len(nfe_idx):,}")

    arr = np.load(EMBS_FILE, mmap_mode="r")
    nfe_vecs = arr[nfe_idx]
    centroid = np.mean(nfe_vecs, axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    # 3. Calcular similaridade cosseno
    print(f"\n3. Calculando similaridade cosseno para todos os {total_docs:,} documentos...")
    sims = np.dot(arr, centroid)
    print(f"   • Similaridade: Min={sims.min():.4f}, Max={sims.max():.4f}, Média={sims.mean():.4f}")

    idx_95 = np.where(sims >= 0.95)[0]
    total_cand = len(idx_95)
    print(f"   • Documentos com similaridade >= 0.95: {total_cand:,}")

    # 4. Classificar candidatos
    already_nfe = []
    conflict_docs = []
    new_nfe_docs = []

    for i in idx_95:
        doc_id = doc_names[i]
        sim_val = float(sims[i])
        current_class = norm_hist.get(doc_id)
        if current_class == "nfe":
            already_nfe.append((doc_id, sim_val))
        elif current_class is not None:
            conflict_docs.append((doc_id, current_class, sim_val))
        else:
            new_nfe_docs.append((doc_id, sim_val))

    print(f"   • Já rotulados como NF-e           : {len(already_nfe):,}")
    print(f"   • Já rotulados com outra classe    : {len(conflict_docs):,} (preservados sem alteração)")
    for c_id, c_cls, c_sim in conflict_docs:
        print(f"       -> Doc {c_id}: classe='{c_cls}', sim={c_sim:.4f}")
    print(f"   • Novos a serem anotados como NF-e : {len(new_nfe_docs):,}")

    # 5. Atualizar annotations_history.json
    print(f"\n5. Atualizando {HISTORY_FILE.name} com {len(new_nfe_docs):,} novas NF-e...")
    for doc_id, _ in new_nfe_docs:
        history[doc_id] = "nfe"

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    new_total = len(history)
    new_nfe = sum(1 for v in history.values() if v == "nfe")
    print(f"   ✓ Novo total geral de anotações: {new_total:,} (+{new_total - prev_total:,})")
    print(f"   ✓ Novo total de NF-e           : {new_nfe:,} (+{new_nfe - prev_nfe:,})")

    # 6. Sincronizar com PostgreSQL
    print(f"\n6. Sincronizando novos documentos no PostgreSQL ({DB_URL})...")
    with open(YEAR_FILE, "r", encoding="utf-8") as f:
        pdf_to_year = json.load(f)

    try:
        with psycopg.connect(DB_URL) as conn:
            with conn.cursor() as cur:
                rows_to_upsert = []
                for doc_id, _ in new_nfe_docs:
                    d_int = int(doc_id)
                    ano = pdf_to_year.get(f"{doc_id}.pdf", 2024)
                    caminho = f"/media/ssd2/datasets/CEAP/{doc_id}.pdf"
                    rows_to_upsert.append((d_int, ano, caminho, "baixado", "nfe"))

                batch_size = 2000
                total_batches = (len(rows_to_upsert) + batch_size - 1) // batch_size
                for b in range(total_batches):
                    chunk = rows_to_upsert[b * batch_size : (b + 1) * batch_size]
                    cur.executemany("""
                        INSERT INTO documento (ide_documento, ano, caminho_arquivo, status, classe_predita)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (ide_documento) DO UPDATE SET
                            status = 'baixado',
                            classe_predita = 'nfe';
                    """, chunk)
                conn.commit()
        print(f"   ✓ {len(rows_to_upsert):,} documentos sincronizados com sucesso na tabela 'documento'!")
    except Exception as e:
        print(f"   [AVISO] Erro na sincronização com PostgreSQL: {e}")

    # 7. Salvar relatório de auditoria
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metodo": "ArcFace metric learning 128D - Cosine Similarity >= 0.95",
        "limiar_similaridade": 0.95,
        "total_documentos_sim_ge_95": total_cand,
        "ja_rotulados_nfe": len(already_nfe),
        "conflitos_preservados": [
            {"doc_id": c[0], "classe": c[1], "similaridade": c[2]} for c in conflict_docs
        ],
        "novos_anotados_nfe": len(new_nfe_docs),
        "total_historico_anterior": prev_total,
        "total_nfe_anterior": prev_nfe,
        "total_historico_novo": new_total,
        "total_nfe_novo": new_nfe,
        "amostras_novas_top10": [
            {"doc_id": doc_id, "similaridade": sim} for doc_id, sim in sorted(new_nfe_docs, key=lambda x: -x[1])[:10]
        ]
    }
    with open(AUDIT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    print(f"\n7. Relatório de auditoria salvo em: {AUDIT_REPORT.name}")

    print("\n" + "=" * 76)
    print(f" IMPORTAÇÃO CONCLUÍDA EM {time.time()-t0:.2f}s!")
    print(f" Total de NF-e no Dataset: {new_nfe:,}")
    print(f" Total Geral Rotulado    : {new_total:,}")
    print("=" * 76)


if __name__ == "__main__":
    main()
