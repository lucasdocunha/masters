# CEAP · Classificação, clusterização e rotulagem ativa

Pesquisa de Mestrado sobre comprovantes fiscais da **Cota para o Exercício da Atividade Parlamentar (CEAP)** da Câmara dos Deputados (2014–2026): download, representação multimodal, clusterização e rotulagem ativa com Label Studio.

> Estatísticas do dataset, taxonomia de classes e benchmark de extração: [`docs/DATASET_CEAP.md`](docs/DATASET_CEAP.md).

---

## Estrutura

```
masters-data/
├── src/dados/          biblioteca importável (testada)
│   ├── config.py       caminhos centrais (única fonte de verdade)
│   ├── ceap/           download dos metadados e dos PDFs
│   ├── clustering/     K-Means / FAISS, merge de clusters
│   ├── extraction/     avaliação de extração, cliente Gemini
│   ├── labeling/       tarefas do Label Studio, amostragem
│   ├── visualization/  projeções 3D e galerias
│   ├── metric_learning/ ArcFace / projeção métrica
│   ├── database/       importação no PostgreSQL
│   └── web/            gerador de dados do site de inspeção
├── scripts/            entry points (um por etapa)
│   ├── clustering/     geração de espaços latentes e jobs Slurm
│   ├── extraction/     extração com LightOnOCR / VLM e benchmarks
│   ├── labeling/       preparação do dataset de rotulagem
│   └── web/            site, dados do espaço latente e deploy (Vercel)
├── tests/              testes unitários (pytest)
├── data/               dados em camadas (ver abaixo)
├── web/                site estático de inspeção
├── sql/                esquema do banco
└── docs/               documentação do dataset e figuras
```

**Regra:** o que é importado por testes ou por outro módulo fica em `src/dados/`; o que é executado diretamente fica em `scripts/`.

### Camadas de dados

| Pasta | Conteúdo | Versionado |
| :--- | :--- | :---: |
| `data/raw/` | `Ano-*.json(.zip)` da Câmara, amostra de PDFs | não |
| `data/processed/` | embeddings, `.npz`, tarefas do Label Studio | não |
| `data/models/` | histórico de anotações, cabeça de projeção métrica | parcial |
| `data/labeling/` | decisões aceitas por classe | não |
| `data/reports/` | clusterizações (`clusters/`) e visualizações 3D (`visualizations/`) | sim |
| `data/evaluation/` | relatórios de avaliação e benchmark | sim |

Os ~1,4 M PDFs ficam fora do repositório, em `CEAP_PDF_DIR` (padrão `/media/ssd2/datasets/CEAP`). As pastas de validação manual vão para `CEAP_DESKTOP_DIR` (padrão `~/Desktop`).

---

## Instalação

Pré-requisito: [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups                 # núcleo + testes
uv sync --all-groups --all-extras    # tudo (torch, OCR, Gemini, API)
```

Os extras são opcionais: `pdf`, `ocr`, `ml`, `viz`, `gemini`.

---

## Comandos principais

```bash
# Testes
uv run pytest

# Download dos metadados (Ano-*.json.zip, 2014–2026) para data/raw/
uv run ceap-download-metadata

# Download dos PDFs listados nos JSONs (requer armazenamento externo)
CEAP_PDF_DIR=/caminho/para/pdfs uv run ceap-download-pdfs

# O mesmo download em um job Slurm: ajuste DEST e REPO em scripts/ceap/slurm_download_pdfs.sh

# Gerar os dados do site e abri-lo localmente
uv run python scripts/web/build_site.py
cd web && python3 -m http.server 8000     # http://localhost:8000

# Clusterização em cluster Slurm
bash scripts/clustering/submit_cluster_jobs.sh

# Label Studio
docker compose -f docker-compose.labelstudio.yml up -d
```

Os scripts devem ser executados a partir da raiz do repositório (os caminhos relativos dependem disso).

---

## Site de inspeção (`web/`)

Site estático, sem framework nem etapa de build. Mostra:

- **Visão geral** — contagens consolidadas e ambientes.
- **Ambientes** — cada clusterização, seus clusters, subcotas dominantes e miniaturas dos documentos.
- **Documentos** — busca e filtro por classe nos 25.716 documentos do dataset de rotulagem.
- **Espaço latente** — projeção 3D (Three.js) dos 1,34 M pontos nos quatro espaços: DINOv2, ColPali, combinado e métrico.
- **Tarefas** — anotações por classe e status do dataset.
- **Rotular** — um documento por vez (PDF + botões/atalhos de classe), em filas por classe: candidatos mais próximos do centróide, auditoria (rotulados menos típicos) e os tirados da pasta.
- **Pasta por classe** — grade com as miniaturas dos candidatos mais próximos do centróide; tire os que não são da classe e confirme o resto.
- **Campos das notas** — o que o modelo GVQA leu na página 1 de cada NF-e/NFC-e, sobre o PDF da Câmara, com a situação dada por regras (`src/dados/web/itens.py`). Rotula-se só os itens (padrão), só as demais infos (emitente, destinatário, totais…) ou tudo. Campos que faltam podem ser anotados, marcados na página e submetidos por quem entrar com nome (ou apelido) e a senha da rotulação (`EDITOR_PASSWORD`): cada envio é um commit que acrescenta uma linha a `data/labeling/itens_site.jsonl` (`item_rows` e/ou `doc_fields`; de cada parte vale a última linha da nota). Além dos campos do modelo há impostos (`bc_icms`, `vicms`, `aliq_icms`, `vipi`, `aliq_ipi`, `bc_icms_st`, `vicms_st`), `vdesc` e `vtrib`; colunas criadas no site são gravadas com o nome digitado em `label`. Dados gerados por `uv run python scripts/web/build_itens.py`.
- **Resultados** — relatórios de avaliação e benchmark.
- **Modelos** — espaços comparados e artefatos treinados.
- **Logs** — últimas 200 linhas de `slurm-*.out` e `*.log`.
- **Arquivos** — catálogo de todos os artefatos, com pré-visualização de JSON, CSV e Markdown.

### Desempenho

O site foi desenhado para carregar pouco e sob demanda:

| Item | Tamanho aproximado |
| :--- | ---: |
| `data/manifest.json` + JSONs de ambientes/modelos/logs | ~200 KB |
| Miniaturas WebP (650 documentos, 360 px) | ~8 MB |
| Dataset do espaço latente (`plotly_dataset.json.gz`) | 1,8 MB |
| Pontos do espaço latente (`data/latent/`, só nessa página) | ~60 MB |

As miniaturas são geradas a partir dos PNGs originais (187 MB). `data/processed/web_legacy/` guarda os arquivos de origem dos pontos do espaço latente.

Para publicar no Vercel: `uv run python scripts/web/deploy_to_vercel.py`.

### Rotulagem pelo site

A fonte da verdade dos rótulos é o CSV dos documentos rotulados, versionado em partes:
`data/rotulos/parte_NNNN.csv`, uma por faixa de 25.000 `doc_id` (~1 MB cada; a API do GitHub recusa arquivos
acima de ~40 MB). O site grava nelas direto no GitHub: cada "Salvar no git" / "Confirmar" vira **um commit**
que altera só as partes afetadas e acrescenta as mudanças em `data/labeling/correcoes_site.csv` (log de
auditoria, também usado para o site mostrar as classes novas antes do próximo deploy). Depois de rotular,
`git pull` e, se quiser o arquivo único, `uv run python scripts/export_dataset_csv.py --juntar`
(gera `data/ceap_documentos_rotulados.csv`, não versionado).

| Variável no Vercel | Valor |
| :--- | :--- |
| `EDITOR_PASSWORD` | senha pedida no site |
| `GITHUB_TOKEN` | token fine-grained com só *Contents: read and write* neste repositório |
| `GITHUB_REPO` | `lucasdocunha/masters` |
| `GITHUB_BRANCH` | `main` (ou uma branch de teste) |

```bash
# Filas de revisão (no cluster, onde estão os embeddings métricos 128-D); depois publique o site
uv run python scripts/labeling/build_review_queues.py
uv run python scripts/labeling/build_review_queues.py --coords-3d   # prévia com as coordenadas 3D do site

# Recriar as partes a partir do histórico antigo (sobrescreve classes vindas do site!)
uv run python scripts/export_dataset_csv.py --do-historico
```

**Sincronização.** `data/rotulos/` é a única fonte da verdade; `data/models/annotations_history.json` é uma
cópia gerada para os scripts do cluster. O Espaço latente aberto recebe as mudanças na hora quando outra aba
do mesmo navegador salva, e a cada 15 s quando vêm de outro lugar.

```bash
# Depois de git pull (rótulos feitos pelo site): partes -> histórico
uv run python scripts/labeling/sync_labels.py

# Depois de um script do cluster mudar o histórico (ex.: importar_nfe_arcface_95.py): histórico -> partes.
# Só entra o que mudou desde o último commit, então o que veio do site não é revertido.
uv run python scripts/labeling/sync_labels.py --importar-historico

# Antes de publicar: classes do espaço latente a partir das partes (não mexe nas coordenadas)
uv run python scripts/web/refresh_latent_classes.py

uv run python scripts/labeling/sync_labels.py --verificar   # partes == histórico?
```

`uv run pytest` falha se o histórico tiver mudanças que não estão nas partes nem no log do site.

Os PDFs vêm da Câmara: o modo documento os mostra direto; as miniaturas da pasta passam por `api/pdf`
(só aceita URLs de comprovantes da cota) e são desenhadas com pdf.js.

---

## Pipeline

```mermaid
flowchart TD
    A["PDFs CEAP<br>(1,4 M docs · 274 GB)"] --> B["PyMuPDF<br>renderização 150 DPI"]
    B --> C["Embeddings<br>DINOv2 (384-D) + ColPali (128-D)"]
    B --> E_VLM["Modelos VLM<br>(S5-nano, Qwen-4B, Qwen-9B)"]
    C --> D["Métrica (ArcFace 128-D)<br>e K-Means / FAISS"]
    D --> E["Label Studio<br>rotulagem ativa"]
    D --> G["Site de inspeção<br>scripts/web/build_site.py"]
    E_VLM --> H["Extração estruturada de campos<br>e benchmark"]
```

---

## Consulta aos Dados Oficiais do CEAP e Benchmark de Extração

Como consultar qualquer documento fiscal diretamente nos dados abertos da Câmara (via API REST oficial ou nos arquivos em lote) e compará-lo com as predições dos modelos de visão-linguagem (VLM).

### 1. Como bater na API Oficial da Câmara (REST API v2)

A Câmara dos Deputados disponibiliza a **API de Dados Abertos v2** (pública, gratuita e sem necessidade de chave de autenticação) para consulta direta via HTTP:

* **Endpoint de Despesas:** `GET https://dadosabertos.camara.leg.br/api/v2/deputados/{idDeputado}/despesas`
* **Parâmetros principais:** `ano`, `mes`, `itens` (paginação), `ordem`, `ordenarPor`.

#### Exemplo em Python (usando biblioteca padrão `urllib`):
```python
import json
import urllib.request

# Consulta as despesas do parlamentar (ex: id 204379) no ano de 2024
url = "https://dadosabertos.camara.leg.br/api/v2/deputados/204379/despesas?ano=2024&itens=5"
req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})

with urllib.request.urlopen(req) as resp:
    resultado = json.loads(resp.read().decode("utf-8"))

for despesa in resultado.get("dados", []):
    print(f"Documento: {despesa['numDocumento']} | Fornecedor: {despesa['nomeFornecedor']}")
    print(f"CNPJ: {despesa['cnpjCpfFornecedor']} | Valor: R$ {despesa['valorDocumento']}")
    print(f"Data: {despesa['dataDocumento']} | Tipo: {despesa['tipoDocumento']}")
    print(f"Link do Comprovante: {despesa['urlDocumento']}\n")
```

#### Exemplo via cURL no Terminal:
```bash
curl -s "https://dadosabertos.camara.leg.br/api/v2/deputados/204379/despesas?ano=2024&itens=2" | jq .dados
```

### 2. Como consultar documentos nos dados históricos em lote (Bulk Data)

Para pesquisas e processamento massivo (2014–2026), a Câmara fornece os arquivos anuais consolidados em `Ano-<ano>.json.zip` (`data/raw/Ano-<ano>.json`). A função abaixo busca instantaneamente qualquer comprovante pelo seu `idDocumento` único:

```python
import json
from pathlib import Path

def consultar_ceap(doc_id: int):
    """Consulta o registro fiscal oficial do CEAP pelo idDocumento."""
    for ano in range(2014, 2027):
        path = Path(f"data/raw/Ano-{ano}.json")
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for item in json.load(f).get("dados", []):
                if item.get("idDocumento") == doc_id:
                    return item
    return None

registro = consultar_ceap(5452023)
print(json.dumps(registro, indent=2, ensure_ascii=False))
```

### 3. Exemplo Real: Dados do CEAP vs. Extrações dos Modelos

Exemplo do documento **5452023** (NF-e de combustível):
* **PDF Oficial:** [5452023.pdf (Câmara)](https://www.camara.leg.br/cota-parlamentar/documentos/publ/1282/2014/5452023.pdf)
* **Arquivo Local:** `/media/ssd2/datasets/CEAP/5452023.pdf`

#### Retorno Oficial do CEAP (Ground Truth):
```json
{
  "idDocumento": 5452023,
  "nomeParlamentar": "Nilson Pinto",
  "cpf": "02875900200",
  "idDeputado": 74352,
  "siglaUF": "PA",
  "siglaPartido": "PSDB",
  "descricao": "COMBUSTÍVEIS E LUBRIFICANTES.",
  "fornecedor": "POSTO UMARIZAL",
  "cnpjCPF": "140.826.480/0016-9 ",
  "numero": "2084",
  "dataEmissao": "2014-06-30T00:00:00",
  "valorDocumento": "4774.03",
  "valorLiquido": "4500",
  "urlDocumento": "https://www.camara.leg.br/cota-parlamentar/documentos/publ/1282/2014/5452023.pdf"
}
```

#### Comparativo de Extração (VLM):
| Campo Avaliado | CEAP (Ground Truth) | S5-nano | Qwen3.5-4B | Qwen3.5-9B |
| :--- | :--- | :--- | :--- | :--- |
| **`numero_nota`** | `2084` | `"000002084"` ✅ | `"000002084"` ✅ | `"000002084"` ✅ |
| **`data_emissao`** | `2014-06-30` | `"2014-06-30"` ✅ | `"2014-06-30"` ✅ | `"2014-06-30"` ✅ |
| **`valor_total_nota`** | `4774.03` | `4774.03` ✅ | `4.77403` *(erro de ponto)* | `4774.03` ✅ |
| **`cnpj_emitente`** | `14082648000169` | `"14082648000169"` ✅ | `"14082648000169"` ✅ | `"14082648000169"` ✅ |
| **`cnpj_destinatario`**| `02875900200` | `"02875900200"` ✅ | `"02875900200"` ✅ | `"02875900200"` ✅ |
| **`chave_de_acesso`** | *(Não consta no CEAP)* | `...000284100020931`<br>*(39 dig — truncou)* | `1514061408264800016955001000002084100020931`<br>*(44 dig completos)* ✅ | `...00002084100020931`<br>*(41 dig — truncou)* |

> O relatório com a avaliação completa dos modelos nas 20.232 NF-e está disponível em [`data/evaluation/relatorio_comparativo_modelos_vlm.md`](data/evaluation/relatorio_comparativo_modelos_vlm.md).

---

## Desenvolvimento

- Caminhos: sempre a partir de `dados.config`, nunca absolutos. Variáveis de ambiente: `CEAP_PDF_DIR`, `CEAP_DESKTOP_DIR`.
- Lint de correção: `uv run ruff check --select F,E9 src scripts tests` (nomes indefinidos, imports mortos, erros de sintaxe).
- Novo script: coloque a lógica reutilizável em `src/dados/<área>/` com teste em `tests/`, e deixe em `scripts/<etapa>/` apenas a casca de linha de comando.
