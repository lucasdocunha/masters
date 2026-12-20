#!/usr/bin/env python3
"""
Script de Auditoria Forense de Metadados: Identificação de Software de Terceiros e Manipulação em PDFs da CEAP.
Analisa a totalidade dos 1.402.334 documentos em /media/ssd2/datasets/CEAP.
"""

import os
import sys
import json
import time
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import pymupdf

DATASET_DIR = "/media/ssd2/datasets/CEAP"
LOOKUP_PATH = "/home/lucas.ocunha/masters/data/pdf_metadata_lookup.json"
ROTULADOS_PATH = "/home/lucas.ocunha/masters/data/ceap_documentos_rotulados.csv"
OUTPUT_DIR = "/home/lucas.ocunha/masters/data/reports"

# Categorização de Softwares
RULES = {
    # 1. Ferramentas Web e Conversores/Manipuladores Online
    "iLovePDF": [r"ilovepdf"],
    "Smallpdf": [r"smallpdf"],
    "PDF24": [r"pdf24", r"geeksoftware"],
    "Canva": [r"canva"],
    "CamScanner / INTSIG": [r"camscanner", r"intsig"],
    "Sejda": [r"sejda"],
    "Soda PDF": [r"soda\s*pdf", r"lulu\s*software"],
    "PDF Candy": [r"pdf\s*candy", r"icecream\s*apps"],
    "Online2PDF": [r"online2pdf"],
    "DocuPub": [r"docupub", r"neevia"],
    "CleverPDF": [r"cleverpdf"],
    "AvePDF": [r"avepdf"],
    "PDF Resizer": [r"pdfresizer"],
    "CombinePDF / PDFsam": [r"combinepdf", r"pdfsam", r"pdf\s*split\s*and\s*merge"],

    # 2. Editores Gráficos (Manipulação Visual / Retoque de Imagem)
    "Adobe Photoshop": [r"photoshop"],
    "CorelDRAW": [r"coreldraw", r"corel\s*draw"],
    "GIMP": [r"gimp"],
    "Adobe Illustrator": [r"illustrator"],
    "Adobe InDesign": [r"indesign"],
    "Paint.NET": [r"paint\.net"],
    "Inkscape": [r"inkscape"],

    # 3. Editores de PDF para Desktop (Edição de Texto/Conteúdo)
    "Nitro PDF / Nitro Pro": [r"nitro\s*pro", r"nitro\s*pdf"],
    "Foxit Editor / PhantomPDF": [r"foxit\s*phantom", r"foxit\s*pdf\s*editor", r"foxit\s*advanced"],
    "Wondershare PDFelement": [r"pdfelement", r"wondershare"],
    "Master PDF Editor": [r"master\s*pdf"],
    "PDF-XChange Editor": [r"pdf-xchange\s*editor", r"tracker\s*software"],
    "ABBYY FineReader": [r"finereader", r"abbyy"],

    # 4. Aplicativos Móveis / Mensageiros
    "WhatsApp": [r"whatsapp"],
    "Adobe Scan": [r"adobe\s*scan"],
    "Genius Scan": [r"genius\s*scan", r"the\s*grizzly\s*labs"],
    "Tiny Scanner": [r"tiny\s*scanner", r"appxy"],
    "Clear Scanner": [r"clear\s*scanner", r"indymobileapp"],
    "Fast Scanner": [r"fast\s*scanner"],
    "TapScanner": [r"tapscanner"],
    "Microsoft Lens / Office Lens": [r"office\s*lens", r"microsoft\s*lens"],

    # 5. Bibliotecas de Geração/Manipulação Programática
    "PyPDF / PyPDF2": [r"pypdf"],
    "ReportLab": [r"reportlab"],
    "FPDF / TCPDF": [r"tcpdf", r"fpdf"],
    "iText": [r"itext"],
    "PDFtk": [r"pdftk"],
    "PDFsharp": [r"pdfsharp"],
    "wkhtmltopdf": [r"wkhtmltopdf"],
}

COMPILED_RULES = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in RULES.items()
}

GROUP_MAPPING = {
    "iLovePDF": "Online / Manipuladores Web",
    "Smallpdf": "Online / Manipuladores Web",
    "PDF24": "Online / Manipuladores Web",
    "Canva": "Online / Manipuladores Web",
    "CamScanner / INTSIG": "Online / Manipuladores Web",
    "Sejda": "Online / Manipuladores Web",
    "Soda PDF": "Online / Manipuladores Web",
    "PDF Candy": "Online / Manipuladores Web",
    "Online2PDF": "Online / Manipuladores Web",
    "DocuPub": "Online / Manipuladores Web",
    "CleverPDF": "Online / Manipuladores Web",
    "AvePDF": "Online / Manipuladores Web",
    "PDF Resizer": "Online / Manipuladores Web",
    "CombinePDF / PDFsam": "Online / Manipuladores Web",

    "Adobe Photoshop": "Softwares Gráficos (Edição Visual)",
    "CorelDRAW": "Softwares Gráficos (Edição Visual)",
    "GIMP": "Softwares Gráficos (Edição Visual)",
    "Adobe Illustrator": "Softwares Gráficos (Edição Visual)",
    "Adobe InDesign": "Softwares Gráficos (Edição Visual)",
    "Paint.NET": "Softwares Gráficos (Edição Visual)",
    "Inkscape": "Softwares Gráficos (Edição Visual)",

    "Nitro PDF / Nitro Pro": "Editores Desktop de PDF",
    "Foxit Editor / PhantomPDF": "Editores Desktop de PDF",
    "Wondershare PDFelement": "Editores Desktop de PDF",
    "Master PDF Editor": "Editores Desktop de PDF",
    "PDF-XChange Editor": "Editores Desktop de PDF",
    "ABBYY FineReader": "Editores Desktop de PDF",

    "WhatsApp": "Apps Móveis / Mensageiros",
    "Adobe Scan": "Apps Móveis / Mensageiros",
    "Genius Scan": "Apps Móveis / Mensageiros",
    "Tiny Scanner": "Apps Móveis / Mensageiros",
    "Clear Scanner": "Apps Móveis / Mensageiros",
    "Fast Scanner": "Apps Móveis / Mensageiros",
    "TapScanner": "Apps Móveis / Mensageiros",
    "Microsoft Lens / Office Lens": "Apps Móveis / Mensageiros",

    "PyPDF / PyPDF2": "Bibliotecas / Scripts",
    "ReportLab": "Bibliotecas / Scripts",
    "FPDF / TCPDF": "Bibliotecas / Scripts",
    "iText": "Bibliotecas / Scripts",
    "PDFtk": "Bibliotecas / Scripts",
    "PDFsharp": "Bibliotecas / Scripts",
    "wkhtmltopdf": "Bibliotecas / Scripts",
}

def classify_text(text: str):
    detected = []
    for cat, reg_list in COMPILED_RULES.items():
        if any(r.search(text) for r in reg_list):
            detected.append(cat)
    return detected

def worker_batch(file_paths):
    batch_results = []
    for p in file_paths:
        fname = os.path.basename(p)
        try:
            doc = pymupdf.open(p)
            meta = doc.metadata or {}
            prod = (meta.get("producer") or "").strip()
            creat = (meta.get("creator") or "").strip()
            c_date = (meta.get("creationDate") or "").strip()
            m_date = (meta.get("modDate") or "").strip()
            pages = doc.page_count
            is_rep = bool(doc.is_repaired) if hasattr(doc, "is_repaired") else False
            doc.close()
            
            combined = f"{prod} ||| {creat}"
            detected = classify_text(combined)
            
            # Checagem de modificação temporal
            is_mod = bool(m_date and c_date and m_date != c_date)
            
            batch_results.append((fname, prod, creat, detected, is_mod, is_rep, pages))
        except Exception:
            batch_results.append((fname, "", "", [], False, False, 0))
    return batch_results

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=== Iniciando Auditoria de Metadados na Base da CEAP ===")
    
    # Carregar lookup de metadados
    print(f"Carregando {LOOKUP_PATH}...")
    t0 = time.time()
    with open(LOOKUP_PATH, "r", encoding="utf-8") as f:
        lookup = json.load(f)
    print(f"Lookup carregado: {len(lookup):,} documentos ({time.time() - t0:.2f}s)")

    # Coletar arquivos PDF
    print(f"Varrendo diretório {DATASET_DIR}...")
    t0 = time.time()
    pdf_files = []
    for entry in os.scandir(DATASET_DIR):
        if entry.name.endswith(".pdf"):
            pdf_files.append(entry.path)
    print(f"Total de PDFs encontrados: {len(pdf_files):,} ({time.time() - t0:.2f}s)")

    # Dividir em lotes
    chunk_size = 2000
    chunks = [pdf_files[i:i + chunk_size] for i in range(0, len(pdf_files), chunk_size)]
    total_chunks = len(chunks)
    print(f"Iniciando extração em paralelo ({total_chunks} lotes de {chunk_size} arquivos) com 28 workers...")

    # Processamento paralelo
    t0 = time.time()
    processed_count = 0
    tool_counter = Counter()
    group_counter = Counter()
    any_third_party_count = 0
    ilovepdf_by_year = Counter()
    ilovepdf_by_subcota = Counter()
    ilovepdf_by_fornecedor = Counter()
    third_party_by_year = Counter()
    total_by_year = Counter()
    mod_date_diff_count = 0
    is_repaired_count = 0
    
    # Amostras para salvar
    ilovepdf_samples = []

    with ProcessPoolExecutor(max_workers=28) as pool:
        for chunk_idx, chunk_res in enumerate(pool.map(worker_batch, chunks), 1):
            for fname, prod, creat, detected, is_mod, is_rep, pages in chunk_res:
                processed_count += 1
                if is_mod:
                    mod_date_diff_count += 1
                if is_rep:
                    is_repaired_count += 1
                
                # Info da CEAP
                meta_info = lookup.get(fname, {})
                ano = meta_info.get("ano", "Desconhecido")
                subcota = meta_info.get("subcota", "Desconhecida")
                fornecedor = meta_info.get("fornecedor", "Desconhecido")
                total_by_year[ano] += 1

                if detected:
                    any_third_party_count += 1
                    third_party_by_year[ano] += 1
                    for tool in detected:
                        tool_counter[tool] += 1
                        grp = GROUP_MAPPING.get(tool, "Outros")
                        group_counter[grp] += 1

                    if "iLovePDF" in detected:
                        ilovepdf_by_year[ano] += 1
                        ilovepdf_by_subcota[subcota] += 1
                        ilovepdf_by_fornecedor[fornecedor] += 1
                        if len(ilovepdf_samples) < 500:
                            ilovepdf_samples.append({
                                "arquivo": fname,
                                "ano": ano,
                                "subcota": subcota,
                                "fornecedor": fornecedor,
                                "producer": prod,
                                "creator": creat,
                                "mod_diferente": is_mod,
                                "reparado": is_rep,
                                "paginas": pages
                            })

            if chunk_idx % 50 == 0 or chunk_idx == total_chunks:
                elapsed = time.time() - t0
                speed = processed_count / elapsed
                pct = (processed_count / len(pdf_files)) * 100
                print(f"Progresso: {processed_count:,}/{len(pdf_files):,} ({pct:.1f}%) | "
                      f"Velocidade: {speed:.0f} docs/s | iLovePDF: {tool_counter['iLovePDF']:,} | "
                      f"Tempo: {elapsed:.1f}s")

    total_time = time.time() - t0
    print(f"\nExtração concluída em {total_time:.2f}s ({processed_count / total_time:.1f} docs/s)!")

    # Montar relatório consolidado
    relatorio = {
        "total_documentos_analisados": processed_count,
        "tempo_execucao_segundos": round(total_time, 2),
        "documentos_com_software_terceiros": {
            "total": any_third_party_count,
            "porcentagem": round((any_third_party_count / processed_count) * 100, 2)
        },
        "detalhe_ilovepdf": {
            "total": tool_counter["iLovePDF"],
            "porcentagem": round((tool_counter["iLovePDF"] / processed_count) * 100, 2),
            "por_ano": dict(sorted(ilovepdf_by_year.items())),
            "top_10_subcotas": dict(ilovepdf_by_subcota.most_common(10)),
            "top_10_fornecedores": dict(ilovepdf_by_fornecedor.most_common(10))
        },
        "contagem_por_software": dict(tool_counter.most_common()),
        "contagem_por_grupo": dict(group_counter.most_common()),
        "por_ano_geral": {
            str(y): {
                "total_docs": total_by_year[y],
                "software_terceiros": third_party_by_year[y],
                "ilovepdf": ilovepdf_by_year[y],
                "pct_terceiros": round((third_party_by_year[y] / total_by_year[y]) * 100, 2) if total_by_year[y] else 0,
                "pct_ilovepdf": round((ilovepdf_by_year[y] / total_by_year[y]) * 100, 2) if total_by_year[y] else 0
            }
            for y in sorted(total_by_year.keys(), key=lambda x: str(x))
        },
        "indicadores_forenses_adicionais": {
            "data_modificacao_diferente_criacao": {
                "total": mod_date_diff_count,
                "porcentagem": round((mod_date_diff_count / processed_count) * 100, 2)
            },
            "documentos_reparados_xref": {
                "total": is_repaired_count,
                "porcentagem": round((is_repaired_count / processed_count) * 100, 2)
            }
        }
    }

    # Salvar JSON
    json_path = os.path.join(OUTPUT_DIR, "relatorio_software_terceiros_ceap.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)
    print(f"\nRelatório salvo em: {json_path}")

    # Salvar Amostras CSV
    csv_samples_path = os.path.join(OUTPUT_DIR, "amostras_ilovepdf_detalhes.csv")
    import csv
    if ilovepdf_samples:
        keys = ilovepdf_samples[0].keys()
        with open(csv_samples_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(ilovepdf_samples)
        print(f"Amostras salvas em: {csv_samples_path}")

    # Exibir resumo no console
    print("\n" + "="*70)
    print("                RESUMO EXECUTIVO FORENSE DA CEAP")
    print("="*70)
    print(f"Total de Documentos Analisados: {processed_count:,}")
    print(f"Documentos com Softwares de Terceiros: {any_third_party_count:,} ({relatorio['documentos_com_software_terceiros']['porcentagem']}%)")
    print(f"Documentos com iLovePDF: {tool_counter['iLovePDF']:,} ({relatorio['detalhe_ilovepdf']['porcentagem']}%)")
    print(f"Documentos Modificados Após Criação (ModDate != CreationDate): {mod_date_diff_count:,} ({relatorio['indicadores_forenses_adicionais']['data_modificacao_diferente_criacao']['porcentagem']}%)")
    print(f"Documentos com Reparação Estrutural/Xref: {is_repaired_count:,} ({relatorio['indicadores_forenses_adicionais']['documentos_reparados_xref']['porcentagem']}%)")
    print("\nDetalhamento por Grupo:")
    for grp, cnt in group_counter.most_common():
        pct = (cnt / processed_count) * 100
        print(f"  - {grp:35s}: {cnt:7,} ({pct:5.2f}%)")
    
    print("\nTop 10 Softwares Mais Usados:")
    for sw, cnt in tool_counter.most_common(10):
        pct = (cnt / processed_count) * 100
        print(f"  - {sw:30s}: {cnt:7,} ({pct:5.2f}%)")

if __name__ == "__main__":
    main()
