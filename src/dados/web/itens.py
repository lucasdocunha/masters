"""Qualidade dos itens previstos pelo GVQA e os dados da página "Campos das notas" do site.

As regras olham só a tabela de produtos. A referência externa é o ``valor_documento`` oficial da Câmara,
que não vem do modelo. Elas acham erros prováveis; não substituem a leitura do PDF.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from dados.gvqa.schema import ALL_KNOWN_DOC_FIELDS
from dados.gvqa.validators import parse_br_number

CAMPOS = ["codigo", "descricao", "ncm", "cst", "cfop", "unidade", "qtd", "vunit", "vtotal", "vicms"]
STATUS = ["correta", "valores_ok", "total_difere", "errada", "sem_itens"]
# Motivos que derrubam os números; os demais são de texto/códigos.
NUMERICOS = ["falta_qtd", "falta_vunit", "falta_vtotal", "conta_nao_fecha", "linha_repetida", "resposta_cortada",
             "soma_difere"]
TEXTUAIS = ["falta_descricao", "descricao_so_numeros", "codigo_anp_na_descricao", "palavra_rara", "falta_codigo",
            "codigo_igual_ncm", "codigo_varia", "ncm_invalido", "ncm_incomum", "cst_invalido", "cst_incomum",
            "cfop_invalido", "cfop_incomum"]
MOTIVOS = NUMERICOS + TEXTUAIS
PDF_URL = re.compile(r"https://www\.camara\.leg\.br/cota-parlamentar/documentos/publ/(\d+)/(\d{4})/(\d+)\.pdf")
POR_PARTE = 200
MAX_TEXTO = 300  # o mesmo limite de api/itens.js

# O modelo escreve alguns rótulos em caixa baixa ou com nome parecido; o site usa os nomes do schema.
ROTULOS_DOC = {f.lower(): f for f in ALL_KNOWN_DOC_FIELDS} | {
    f"{p}_{curto}": f"{p}_endereco_{longo}" for p in ("emit", "dest", "entrega", "retirada")
    for curto, longo in (("xender", "logradouro"), ("xmun", "municipio"))}


def digitos(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))


def numero(s: Any) -> float | None:
    """Como ``parse_br_number``, mas "9,600000" é 9,6 (uma vírgula só, sem ponto, é sempre decimal)."""
    t = re.sub(r"[^\d,.\-]", "", str(s or ""))
    return parse_br_number(t.replace(",", ".") if t.count(",") == 1 and "." not in t else t)


def casas(s: str) -> int:
    m = re.search(r"[,.](\d+)\D*$", s)
    return len(m.group(1)) if m else 0


def normalizar(s: str) -> str:
    ascii_ = unicodedata.normalize("NFKD", s.upper()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^A-Z0-9 ]", " ", ascii_).split())


def palavras(s: str) -> set[str]:
    return {w for w in normalizar(s).split() if len(w) >= 4 and w.isalpha()}


def textos(row: dict[str, Any]) -> dict[str, str]:
    d: dict[str, str] = {}
    for f in row.get("fields", []):
        d.setdefault(f.get("label"), str(f.get("text") or "").strip())
    return d


class Frequencias:
    """Quantas notas usam cada palavra, NCM, CST e CFOP: um valor quase único costuma ser erro de leitura."""

    def __init__(self, registros: Iterable[dict[str, Any]]) -> None:
        self.palavra: Counter[str] = Counter()
        self.pares: dict[str, dict[str, Counter[str]]] = {k: defaultdict(Counter) for k in ("ncm", "cfop", "cst")}
        for r in registros:
            linhas = [textos(x) for x in r["item_rows"]]
            self.palavra.update({w for d in linhas for w in palavras(d.get("descricao", ""))})
            vistos = {(campo, chave, valor) for d in linhas for campo, chave, valor in self._pares(d)}
            for campo, chave, valor in vistos:
                self.pares[campo][chave][valor] += 1

    @staticmethod
    def _pares(d: dict[str, str]) -> Iterator[tuple[str, str, str]]:
        ncm = digitos(d.get("ncm"))
        yield "ncm", normalizar(d.get("descricao", "")), ncm
        yield "ncm", "*", ncm
        for campo in ("cfop", "cst"):
            yield campo, ncm, digitos(d.get(campo))
            yield campo, "*", digitos(d.get(campo))

    def incomuns(self, d: dict[str, str]) -> set[str]:
        achados = set()
        for campo, chave, valor in self._pares(d):
            c = self.pares[campo][chave]
            total = c.total()
            if (chave == "*" and c[valor] < 5) or (chave != "*" and total >= 50 and c[valor] < 0.02 * total):
                achados.add(f"{campo}_incomum")
        return achados


def motivos(r: dict[str, Any], freq: Frequencias) -> set[str]:
    m: set[str] = set()
    soma = 0.0
    caixas: Counter[str] = Counter()
    codigos: dict[str, set[str]] = defaultdict(set)
    for row in r["item_rows"]:
        d = textos(row)
        v = {k: numero(d.get(k)) for k in ("qtd", "vunit", "vtotal")}
        m |= {f"falta_{k}" for k, x in v.items() if x is None}
        q, u, t = v["qtd"], v["vunit"], v["vtotal"]
        if q is not None and u is not None and t is not None:
            # folga = arredondamento das casas impressas, nunca mais que 1% do total
            folga = 0.011 + 0.5 * 10 ** -casas(d["qtd"]) * u + 0.5 * 10 ** -casas(d["vunit"]) * q
            if abs(q * u - t) > min(folga, max(0.02, 0.01 * t)):
                m.add("conta_nao_fecha")
        soma += t or 0
        caixas[str([f.get("bbox_2d") for f in row.get("fields", []) if f.get("label") in ("qtd", "vtotal")])] += 1

        desc, ncm, codigo = d.get("descricao", ""), digitos(d.get("ncm")), d.get("codigo", "")
        if not desc:
            m.add("falta_descricao")
        elif len(re.findall(r"[^\W\d_]", desc)) < 3:
            m.add("descricao_so_numeros")
        else:
            codigos[normalizar(desc)].add(codigo)
            if re.match(r"\d{8,}\b", desc):
                m.add("codigo_anp_na_descricao")
            if any(freq.palavra[w] < 3 for w in palavras(desc)):
                m.add("palavra_rara")
        if not codigo:
            m.add("falta_codigo")
        elif len(ncm) == 8 and digitos(codigo) == ncm:
            m.add("codigo_igual_ncm")
        if len(ncm) != 8:
            m.add("ncm_invalido")
        if not re.fullmatch(r"[1-7][.,]?\d{3}", d.get("cfop", "")):
            m.add("cfop_invalido")
        cst = d.get("cst", "")
        if not re.fullmatch(r"\d{2,4}|\d/\d{2}", cst) or cst == digitos(d.get("cfop")):
            m.add("cst_invalido")  # em nota de serviço o CST vem vazio e o modelo repete o CFOP
        m |= {x for x in freq.incomuns(d) if x.replace("incomum", "invalido") not in m}
    if any(len(c) > 1 for c in codigos.values()):
        m.add("codigo_varia")
    if caixas and max(caixas.values()) > 1:
        m.add("linha_repetida")
    if r["parse_meta"]["items_kie"].get("truncated_recovered"):
        m.add("resposta_cortada")
    oficial = numero(r["ceap"].get("valor_documento"))
    if oficial is None or abs(soma - oficial) > 0.021:
        m.add("soma_difere")
    return m


def classificar(r: dict[str, Any], m: set[str]) -> str:
    if not r["item_rows"]:
        return "sem_itens"
    numericos = m & set(NUMERICOS)
    if numericos == {"soma_difere"}:
        return "total_difere"
    if numericos:
        return "errada"
    return "valores_ok" if m else "correta"


def modelo(r: dict[str, Any]) -> str:
    chave = next((digitos(f.get("text")) for f in r["doc_fields"] if f.get("label") == "chave_acesso"), "")
    return chave[20:22] if len(chave) == 44 and chave[20:22] in ("55", "65") else ""


def campos_doc(r: dict[str, Any]) -> list[list[Any]]:
    """``[rótulo, texto, x0, y0, x1, y1]`` de cada campo fora dos itens; rótulo repetido ganha ``_2``, ``_3``…"""
    vistos: Counter[str] = Counter()
    campos = []
    for f in r["doc_fields"]:
        texto = " ".join(str(f.get("text") or "").split())[:MAX_TEXTO]
        if not texto:
            continue
        cru = re.sub(r"[^\w .%/()-]", "_", str(f["label"])).strip()
        rotulo = ROTULOS_DOC.get(cru.lower(), cru)[:50]
        vistos[rotulo] += 1
        campos.append([rotulo if vistos[rotulo] == 1 else f"{rotulo}_{vistos[rotulo]}", texto, *(f.get("bbox_2d") or [])])
    return campos


def ler_predicoes(preds: Path) -> Iterator[dict[str, Any]]:
    for path in sorted(preds.glob("lotes/shard_*/predictions_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for linha in f:
                try:
                    yield json.loads(linha)
                except json.JSONDecodeError:
                    continue  # linha cortada por job interrompido


def gravar_gz(path: Path, obj: Any) -> int:
    dados = gzip.compress(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0)
    path.write_bytes(dados)
    return len(dados)


def gerar(preds: Path, destino: Path) -> dict[str, Any]:
    """Grava ``index.json.gz`` (uma linha por nota), ``parte_NNN.json.gz`` (itens com caixas) e
    ``doc_NNN.json.gz`` (demais campos com caixas); este e ``oficial.json.gz`` (CNPJ e emissão da Câmara) só
    são baixados em "Demais infos" e "Tudo".

    Os demais campos trazem CPF, endereço e telefone como estão nos PDFs que a Câmara publica; ir para o
    site e o repositório públicos foi decisão do autor (22/12/2026).
    """
    freq = Frequencias(ler_predicoes(preds))
    notas: dict[str, tuple[list[Any], list[Any], list[Any], list[str]]] = {}
    for r in ler_predicoes(preds):
        url = PDF_URL.fullmatch(str(r.get("link_documento") or ""))
        if not url or url[3] != r["doc_id"]:
            raise ValueError(f"link inesperado no documento {r['doc_id']}")
        m = motivos(r, freq) if r["item_rows"] else set()
        ceap = r["ceap"]
        resumo = [r["doc_id"], int(url[1]), int(url[2]), STATUS.index(classificar(r, m)), len(r["item_rows"]),
                  modelo(r), ceap.get("fornecedor") or "", numero(ceap.get("valor_documento")),
                  [MOTIVOS.index(x) for x in sorted(m, key=MOTIVOS.index)]]
        itens = []
        for row in r["item_rows"]:
            campos: dict[str, list[Any]] = {}
            for f in row.get("fields", []):
                if f.get("label") in CAMPOS and f.get("text"):
                    campos.setdefault(f["label"], [str(f["text"]), *(f.get("bbox_2d") or [])])
            itens.append([campos.get(c, 0) for c in CAMPOS])
        notas[r["doc_id"]] = (resumo, [r["image_width"], r["image_height"], itens], campos_doc(r),
                             [ceap.get("cnpj_cpf") or "", str(ceap.get("data_emissao") or "")[:10]])
    ordem = sorted(notas)
    random.Random(42).shuffle(ordem)  # ordem aleatória fixa: folhear equivale a amostrar

    destino.mkdir(parents=True, exist_ok=True)
    for velho in destino.glob("*.json.gz"):
        velho.unlink()
    bytes_ = 0
    for i in range(0, len(ordem), POR_PARTE):
        for nome, k in (("parte", 1), ("doc", 2)):
            bytes_ += gravar_gz(destino / f"{nome}_{i // POR_PARTE:03d}.json.gz", [notas[d][k] for d in ordem[i:i + POR_PARTE]])
    bytes_ += gravar_gz(destino / "oficial.json.gz", [notas[d][3] for d in ordem])
    bytes_ += gravar_gz(destino / "index.json.gz", {
        "campos": CAMPOS, "status": STATUS, "motivos": MOTIVOS, "por_parte": POR_PARTE,
        "notas": [notas[d][0] for d in ordem],
    })
    return {"notas": len(ordem), "bytes": bytes_, "status": Counter(STATUS[notas[d][0][3]] for d in ordem),
            "motivos": Counter(MOTIVOS[k] for d in ordem for k in notas[d][0][8])}
