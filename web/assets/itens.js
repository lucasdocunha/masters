// Campos das notas: lista à esquerda, página 1 do PDF no meio e os campos à direita, na ordem do DANFE. Rotula-se
// só os itens (padrão), só as demais infos ou tudo; cada parte é gravada e contada em separado. Quem entra
// com nome e senha arrasta na nota para marcar o campo ativo, confere o texto e submete; api/itens grava no git em
// segundo plano enquanto a próxima nota já está aberta.
import { esc, fetchJsonGz, fmt, loadPdfjs, readJson, readPassword, writeJson, writePassword } from "./labeling.js";

const DRAFTS_KEY = "ceap-itens-rascunhos";
const USER_KEY = "ceap-itens-nome";
const ANNOTATED = "anotadas", DRAFTS = "rascunhos";
const LABELS = {
  correta: "Corretas", valores_ok: "Valores certos, texto ou código a revisar", total_difere: "Só o total difere da Câmara",
  errada: "Erro provável", sem_itens: "Sem itens previstos", [ANNOTATED]: "Anotadas no site", [DRAFTS]: "Rascunhos não submetidos",
};
const CHIPS = {
  correta: "Correta", valores_ok: "Revisar texto ou código", total_difere: "Total difere da Câmara", errada: "Erro provável", sem_itens: "Sem itens",
};
const REASONS = {
  falta_qtd: "falta quantidade", falta_vunit: "falta valor unitário", falta_vtotal: "falta valor total",
  conta_nao_fecha: "quantidade × unitário não dá o total", linha_repetida: "mesma linha lida mais de uma vez",
  resposta_cortada: "resposta do modelo cortada", soma_difere: "soma dos itens difere do valor da Câmara",
  falta_descricao: "falta descrição", descricao_so_numeros: "descrição só com números", codigo_anp_na_descricao: "código ANP dentro da descrição",
  palavra_rara: "palavra incomum na descrição", falta_codigo: "falta código", codigo_igual_ncm: "código igual ao NCM",
  codigo_varia: "mesmo produto com códigos diferentes", ncm_invalido: "NCM ausente ou inválido", ncm_incomum: "NCM incomum para o produto",
  cst_invalido: "CST ausente ou inválido", cst_incomum: "CST incomum", cfop_invalido: "CFOP ausente ou inválido", cfop_incomum: "CFOP incomum",
};
// na ordem das colunas do DANFE
const HEADS = {
  codigo: "Código", descricao: "Descrição", ncm: "NCM", cst: "CST", cfop: "CFOP", unidade: "Unidade", qtd: "Quantidade",
  vunit: "Valor unitário", vtotal: "Valor total", bc_icms: "BC ICMS", vicms: "Valor ICMS", vipi: "Valor IPI",
  aliq_icms: "Alíq. ICMS", aliq_ipi: "Alíq. IPI",
  vdesc: "Desconto", bc_icms_st: "BC ICMS ST", vicms_st: "Valor ICMS ST", vtrib: "Valor tributos",
};
const FIXED = Object.keys(HEADS).slice(0, 14), OPTIONAL = Object.keys(HEADS).slice(14); // opcionais entram por botão
const COLUMNS_KEY = "ceap-itens-colunas"; // campos que esta pessoa acrescentou e que seguem de uma nota para a outra
const ZOOM_KEY = "ceap-itens-zoom";
const address = (p) => ({ [`${p}_xNome`]: "Nome", [`${p}_cnpj_cpf`]: "CNPJ ou CPF", [`${p}_IE`]: "Inscr. estadual", [`${p}_endereco_logradouro`]: "Endereço",
  [`${p}_endereco_bairro`]: "Bairro", [`${p}_endereco_municipio`]: "Município", [`${p}_endereco_uf`]: "UF", [`${p}_endereco_cep`]: "CEP", [`${p}_fone`]: "Telefone" });
// rótulos de src/dados/gvqa/schema.py; `rare` = quadro que muitas notas não têm, então o Enter só passa nele se já houver algo
const GROUPS = [
  { name: "identificacao", title: "Identificação", heads: { chave_acesso: "Chave de acesso", ident_numero: "Número", ident_serie: "Série", data_emissao: "Emissão", natureza_operacao: "Natureza", protocolo_autorizacao: "Protocolo" } },
  { name: "emitente", title: "Emitente", heads: address("emit") },
  { name: "destinatario", title: "Destinatário", heads: address("dest") },
  { name: "cobranca", title: "Fatura e duplicatas", rare: true, heads: { fatura_numero: "Nº da fatura", dup_numero_venc_valor: "Duplicata" } },
  { name: "totais", title: "Totais", heads: { total_vBC: "BC ICMS", total_vICMS: "Valor ICMS", total_vBCST: "BC ICMS ST", total_vST: "Valor ICMS ST", total_vProd: "Produtos", total_vFrete: "Frete", total_vSeg: "Seguro", total_vDesc: "Desconto", total_vOutro: "Outras desp.", total_vIPI: "Valor IPI", total_vTotTrib: "Tributos", total_vnf: "Total da nota" } },
  { name: "transporte", title: "Transporte", rare: true, heads: { transp_xNome: "Nome", transp_cnpj_cpf: "CNPJ ou CPF", transp_IE: "Inscr. estadual", transp_xEnder: "Endereço", transp_xMun: "Município", transp_placa: "Placa", transp_rntc: "ANTT", vol_qvol: "Quantidade", vol_especie: "Espécie", vol_marca: "Marca", vol_numeracao: "Numeração", vol_peso_bruto: "Peso bruto", vol_peso_liquido: "Peso líquido" } },
  { name: "issqn", title: "ISSQN", rare: true, heads: { issqn_vserv: "Serviços", issqn_vbc: "Base de cálculo", issqn_viss: "Valor ISSQN" } },
  { name: "entrega", title: "Local de entrega", rare: true, heads: address("entrega") },
  { name: "retirada", title: "Local de retirada", rare: true, heads: address("retirada") },
  { name: "outros", title: "Outros campos", rare: true, heads: {} },
];
const DOC_HEADS = Object.assign({}, ...GROUPS.map((g) => g.heads));
const baseOf = (f) => (DOC_HEADS[f] ? f : f.replace(/_\d+$/, "")); // "dup_numero_venc_valor_2" é a segunda duplicata
const headOf = (f) => HEADS[f] ?? DOC_HEADS[f] ?? (DOC_HEADS[baseOf(f)] ? `${DOC_HEADS[baseOf(f)]} ${f.match(/\d+$/)[0]}` : f);
const WIDE = new Set(["descricao", "chave_acesso", "natureza_operacao", ...GROUPS.flatMap((g) => Object.keys(g.heads)).filter((f) => /_(xNome|logradouro|xEnder)$/.test(f))]);
const MODES = { itens: ["Itens", ["rows"]], infos: ["Demais infos", ["doc"]], tudo: ["Tudo", ["rows", "doc"]] };
const SAVED = { rows: "item_rows", doc: "doc_fields" };
let mode = "itens"; // vale até recarregar a página
const money = (v) => (v == null ? "—" : Number(v).toLocaleString("pt-BR", { style: "currency", currency: "BRL" }));
const fold = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

// Aceita "1.234,56", "1234.56" e "R$ 3,590". Vírgula única sem ponto é sempre decimal.
export function toNumber(text) {
  const s = String(text ?? "").replace(/[^\d.,-]/g, "");
  if (!/\d/.test(s)) return null;
  const comma = s.lastIndexOf(","), dot = s.lastIndexOf(".");
  const n = Number(comma > dot ? s.replace(/\./g, "").replace(",", ".") : s.replace(/,/g, ""));
  return Number.isNaN(n) ? null : n;
}

// Vivem fora da página para o envio terminar mesmo se a pessoa mudar de seção.
const annotated = new Map();
const drafts = new Map(readJson(DRAFTS_KEY, []).map(([id, d]) => [id, Array.isArray(d) ? { rows: d } : d]));
const persistDrafts = () => writeJson(DRAFTS_KEY, [...drafts]);
const failures = new Map();
let queue = Promise.resolve(), sending = 0;
const toFields = (row) => Object.entries(row).filter(([, c]) => c.text.trim()).map(([label, c]) => ({ label, text: c.text, bbox: c.bbox }));
const toPayload = { rows: (rows) => rows.map(toFields), doc: toFields };
window.addEventListener("beforeunload", (e) => { if (sending) e.preventDefault(); });
async function post(body) {
  try {
    const response = await fetch("api/itens", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const result = await response.json().catch(() => ({}));
    if (response.status === 401) writePassword(null);
    return response.ok ? result : { error: result.error ?? `Erro ${response.status}.` };
  } catch {
    return { error: "Sem conexão com o serviço de anotação." };
  }
}

// Página 1 desenhada uma vez por nota; a próxima fica pronta antes de a pessoa chegar nela.
const pages = new Map();
function renderPage(note) {
  if (pages.has(note.id)) return pages.get(note.id);
  const job = (async () => {
    const lib = await loadPdfjs();
    const task = lib.getDocument({ url: `api/pdf?url=${encodeURIComponent(note.url)}` });
    try {
      const doc = await task.promise;
      const page = await doc.getPage(1);
      const viewport = page.getViewport({ scale: 1800 / page.getViewport({ scale: 1 }).width });
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(viewport.width);
      canvas.height = Math.round(viewport.height);
      const [text] = await Promise.all([
        page.getTextContent().catch(() => ({ items: [] })),
        page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise,
      ]);
      // texto embutido no PDF (quando há), com o centro de cada trecho em fração da página
      const words = text.items.filter((t) => t.str?.trim()).map((t) => {
        const m = lib.Util.transform(viewport.transform, t.transform);
        return { text: t.str, x: (m[4] + (t.width * viewport.scale) / 2) / canvas.width, y: (m[5] - Math.hypot(m[2], m[3]) / 2) / canvas.height };
      });
      return { canvas, words, count: doc.numPages };
    } finally { task.destroy(); }
  })();
  pages.set(note.id, job);
  job.catch(() => pages.delete(note.id));
  if (pages.size > 4) pages.delete(pages.keys().next().value);
  return job;
}

let indexPromise = null;
const parts = new Map();
function loadIndex() {
  indexPromise ??= fetchJsonGz("data/itens/index.json.gz").then((x) => {
    x.notes = x.notas.map(([id, dep, year, status, n, model, supplier, value, reasons], at) => ({
      id, at, n, model, supplier, value, key: fold(supplier), status: x.status[status], reasons: reasons.map((r) => x.motivos[r]),
      url: `https://www.camara.leg.br/cota-parlamentar/documentos/publ/${dep}/${year}/${id}.pdf`,
    }));
    return x;
  }).catch((err) => { indexPromise = null; throw err; });
  return indexPromise;
}
const toCells = (list) => Object.fromEntries(list.map(([f, text, ...bbox]) => [f, { text, bbox: bbox.length === 4 ? bbox : null }]));
async function loadPart(index, note, name) {
  const file = `${name}_${String(Math.floor(note.at / index.por_parte)).padStart(3, "0")}`;
  if (!parts.has(file)) parts.set(file, fetchJsonGz(`data/itens/${file}.json.gz`).catch((err) => { parts.delete(file); throw err; }));
  return (await parts.get(file))[note.at % index.por_parte];
}
async function loadNote(index, note) {
  const [[width, height, items], fields] = await Promise.all([loadPart(index, note, "parte"), MODES[mode][1].includes("doc") ? loadPart(index, note, "doc") : []]);
  const rows = items.map((cells) => toCells(index.campos.map((c, i) => cells[i] && [c, ...cells[i]]).filter(Boolean)));
  return { width, height, rows, doc: toCells(fields) };
}
const savedCells = (fields) => toCells(fields.map((f) => [f.label, f.text, ...(f.bbox_2d ?? [])]));
const withSaved = (data, r) => ({
  ...data,
  ...(r?.item_rows && { rows: r.item_rows.map((row) => savedCells(row.fields)) }),
  ...(r?.doc_fields && { doc: savedCells(r.doc_fields) }),
});

export function mountItems(app, statusArg, idArg) {
  const abort = new AbortController();
  const { signal } = abort;
  let index = null, list = [], position = 0, note = null, data = null, rows = [], doc = {}, words = [];
  let active = null, naming = false, turn = 0, zoom = readJson(ZOOM_KEY, 1), focusNext = false;
  let status = statusArg && LABELS[statusArg] ? statusArg : "", model = "", query = "";
  let user = readJson(USER_KEY, ""), columns = readJson(COLUMNS_KEY, []);
  const canEdit = () => Boolean(user && readPassword());

  app.innerHTML = `<div class="it-app">
    <header class="it-bar"><h1>Campos das notas</h1>
      <div class="segmented it-modes" role="radiogroup" aria-label="O que rotular">${Object.entries(MODES).map(([k, [name]]) => `<button role="radio" data-mode="${k}" aria-checked="${k === mode}">${name}</button>`).join("")}</div>
      <div class="it-net small" role="status"></div>
      <nav class="segmented rot-modes" aria-label="Modo"><a href="#/rotular/nfe">Documento</a><a href="#/pasta/nfe">Pasta</a><a href="#/itens" aria-current="true">Campos</a></nav></header>
    <aside class="it-side"><div class="it-filters">
        <input type="search" id="it-find" placeholder="Fornecedor ou nº da nota" aria-label="Buscar">
        <select id="it-status" aria-label="Situação dos itens"></select>
        <select id="it-model" aria-label="Modelo da nota"><option value="">NF-e e NFC-e</option><option value="55">NF-e (DANFE)</option><option value="65">NFC-e</option><option value="-">Sem chave legível</option></select>
        <div class="it-count small muted"><span id="it-total"></span><button class="link" id="it-csv" type="button">Baixar lista (CSV)</button></div>
      </div><div class="it-list"></div></aside>
    <section class="it-view" aria-label="Nota"><div class="it-tipbar"><span id="it-tip"></span><span id="it-pages" class="small muted"></span>
        <span class="it-zoom"><button class="btn" data-zoom="-1" aria-label="Diminuir a nota">−</button><button class="btn" data-zoom="1" aria-label="Aumentar a nota">+</button></span></div>
      <div class="it-page"><p class="muted it-wait">Carregando notas…</p></div></section>
    <section class="it-panel" aria-label="Campos"></section></div>`;
  const $ = (s) => app.querySelector(s);
  const panel = $(".it-panel"), pageBox = $(".it-page"), listBox = $(".it-list");

  // ---------------------------------------------------------------- lista
  const has = (part) => MODES[mode][1].includes(part);
  const isDone = (id) => MODES[mode][1].every((p) => annotated.get(id)?.[SAVED[p]]);
  const isDraft = (id) => MODES[mode][1].some((p) => drafts.get(id)?.[p]);
  const inStatus = (n, s) => !s || (s === ANNOTATED ? isDone(n.id) : s === DRAFTS ? isDraft(n.id) : n.status === s);
  const inOthers = (n) => (!model || (model === "-" ? !n.model : n.model === model))
    && (!query || n.id.startsWith(query) || n.key.includes(query));
  function drawStatus(base = index.notes.filter(inOthers)) {
    $("#it-status").innerHTML = [["", "Todas as situações"], ...Object.entries(LABELS).filter(([k]) => has("rows") || !CHIPS[k])]
      .map(([k, v]) => `<option value="${k}" ${k === status ? "selected" : ""}>${v} · ${fmt(base.filter((n) => inStatus(n, k)).length)}</option>`).join("");
    return base;
  }
  function filter(keepId) {
    list = drawStatus().filter((n) => inStatus(n, status));
    position = Math.max(0, list.findIndex((n) => n.id === keepId));
    open();
  }
  const stateOf = (n) => (isDraft(n.id) ? "Rascunho" : isDone(n.id) ? "Anotada" : has("rows") ? CHIPS[n.status] : "Por anotar");
  function drawList() {
    const size = 50, start = Math.floor(position / size) * size;
    $("#it-total").textContent = list.length ? `${fmt(position + 1)} de ${fmt(list.length)}` : "0 notas";
    listBox.innerHTML = `${start ? `<button class="it-more" data-go="${start - 1}">Anteriores</button>` : ""}
      ${list.slice(start, start + size).map((n, j) => `<button data-go="${start + j}" ${start + j === position ? 'aria-current="true"' : ""}><b>${esc(n.supplier || "Sem fornecedor")}</b><small>${esc(n.id)} · ${n.n} ${n.n === 1 ? "item" : "itens"}<br><span class="${isDone(n.id) ? "is-done" : ""}">${stateOf(n)}</span></small></button>`).join("")}
      ${start + size < list.length ? `<button class="it-more" data-go="${start + size}">Próximas</button>` : ""}`;
    const on = listBox.querySelector("[aria-current]");
    if (on) listBox.scrollTop = on.offsetTop - listBox.clientHeight / 3;
  }
  function go(k) { if (list[k]) { position = k; open(); } }

  // ---------------------------------------------------------------- nota
  async function open() {
    const mine = ++turn, focus = focusNext;
    focusNext = false;
    active = null;
    naming = false;
    words = [];
    data = null;
    note = list[position] ?? null;
    drawList();
    $("#it-pages").textContent = "";
    drawTip();
    if (!note) { pageBox.innerHTML = ""; panel.innerHTML = `<div class="notice">Nenhuma nota com esses filtros.</div>`; return; }
    history.replaceState(null, "", `#/itens/${status || "todas"}/${note.id}`);
    pageBox.innerHTML = `<p class="muted it-wait">Carregando a nota…</p>`;
    panel.innerHTML = `<p class="muted">Carregando itens…</p>`;
    try {
      const predicted = await loadNote(index, note);
      if (mine !== turn) return;
      data = withSaved(predicted, annotated.get(note.id));
      useDraft();
      start(focus);
      await drawPage(mine);
      const next = list[position + 1];
      if (mine === turn && next && !navigator.connection?.saveData) {
        loadNote(index, next).catch(() => {});
        renderPage(next).catch(() => {});
      }
    } catch (err) {
      if (mine === turn && !signal.aborted) panel.innerHTML = `<div class="notice">${esc(err.message)}</div>`;
    }
  }
  function useDraft() {
    rows = structuredClone(drafts.get(note.id)?.rows ?? data.rows);
    doc = structuredClone(drafts.get(note.id)?.doc ?? data.doc);
  }
  // Começa no primeiro campo vazio, já pronto para marcar.
  function start(focus) {
    if (canEdit() && has("rows") && !rows.length) rows.push({});
    const empty = cells().find(([, , text, rare]) => !text && !rare) ?? cells()[0];
    active = empty ? { k: empty[0], field: empty[1] } : null;
    drawPanel();
    drawBoxes();
    if (focus && active && canEdit()) activate(active.k, active.field, true);
  }

  async function drawPage(mine) {
    try {
      if (!pages.has(note.id)) await new Promise((ok) => setTimeout(ok, 120)); // passando rápido, não baixa cada uma
      if (mine !== turn) return;
      const { canvas, words: found, count } = await renderPage(note);
      if (mine !== turn) return;
      $("#it-pages").textContent = count > 1 ? `Página 1 de ${count}` : "";
      pageBox.innerHTML = `<div class="it-sheet" style="width:${zoom * 100}%"><div class="it-boxes"></div></div>`;
      words = found;
      const sheet = pageBox.firstElementChild;
      sheet.prepend(canvas);
      sheet.addEventListener("pointerdown", startBox);
      drawBoxes();
      const tops = boxed().map(([, , b]) => b[1]);
      pageBox.scrollTop = tops.length ? (Math.min(...tops) / data.height) * sheet.offsetHeight - pageBox.clientHeight / 3 : 0;
    } catch {
      if (mine !== turn || signal.aborted) return;
      // sem o desenho não há marcação, mas a nota continua visível aqui e os campos podem ser escritos
      pageBox.innerHTML = `<iframe class="it-frame" src="${esc(note.url)}" title="PDF da nota ${esc(note.id)}"></iframe>`;
      $("#it-pages").textContent = "Marcação indisponível nesta nota: escreva o texto nos campos";
    }
  }
  const place = (el, [x0, y0, x1, y1]) => Object.assign(el.style, {
    left: `${(x0 / data.width) * 100}%`, top: `${(y0 / data.height) * 100}%`,
    width: `${((x1 - x0) / data.width) * 100}%`, height: `${((y1 - y0) / data.height) * 100}%`,
  });
  function drawBoxes() {
    const layer = pageBox.querySelector(".it-boxes");
    if (!layer) return;
    layer.replaceChildren(...boxed().map(([k, field, bbox]) => {
      const el = document.createElement("div");
      el.className = `it-box${k === active?.k ? " is-item" : ""}`;
      el.dataset.cell = `${k}:${field}`;
      place(el, bbox);
      return el;
    }));
    highlight();
  }
  const keyOf = (c) => (c ? `${c.k}:${c.field}` : "");
  function highlight(key = keyOf(active), scroll) {
    app.querySelectorAll(".is-hi").forEach((el) => el.classList.remove("is-hi"));
    if (!key) return;
    app.querySelectorAll(`[data-cell="${key}"]`).forEach((el) => {
      el.classList.add("is-hi");
      if (!scroll || !el.classList.contains("it-box")) return;
      // rola só a nota, e só se o campo estiver fora da vista
      const v = pageBox.getBoundingClientRect(), r = el.getBoundingClientRect();
      if (r.top < v.top || r.bottom > v.bottom) pageBox.scrollTop += r.top - v.top - v.height / 2;
      if (r.left < v.left || r.right > v.right) pageBox.scrollLeft += r.left - v.left - v.width / 2;
    });
  }
  function drawTip(text) {
    $("#it-tip").innerHTML = text ?? (!active ? "" : !canEdit() ? "Entre à direita para anotar"
      : `Arraste na nota para marcar: <b>${esc(headOf(active.field))}</b> · ${blocks().find((b) => b.k === active.k)?.title ?? ""}`);
    pageBox.classList.toggle("is-editing", canEdit());
  }

  // Arrastar marca o campo ativo; clicar em uma marcação seleciona o campo dela.
  function startBox(e) {
    if (e.button !== 0) return;
    e.preventDefault();
    const sheet = e.currentTarget;
    const at = (ev) => {
      const r = sheet.getBoundingClientRect();
      const clamp = (v, max) => Math.round(Math.min(1, Math.max(0, v)) * max);
      return [clamp((ev.clientX - r.left) / r.width, data.width), clamp((ev.clientY - r.top) / r.height, data.height)];
    };
    const from = at(e), cell = canEdit() ? active : null;
    let box = null;
    const ghost = document.createElement("div");
    ghost.className = "it-box is-hi";
    if (cell) sheet.querySelector(".it-boxes").append(ghost);
    sheet.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const to = at(ev);
      box = [Math.min(from[0], to[0]), Math.min(from[1], to[1]), Math.max(from[0], to[0]), Math.max(from[1], to[1])];
      place(ghost, box);
    };
    const end = (ev) => {
      for (const t of ["pointermove", "pointerup", "pointercancel"]) sheet.removeEventListener(t, t === "pointermove" ? move : end);
      ghost.remove();
      if (ev.type !== "pointerup") return;
      if (box && box[2] - box[0] > 3 && box[3] - box[1] > 3) {
        const row = cell && rowOf(cell.k);
        if (!row) return;
        row[cell.field] = { text: row[cell.field]?.text || textIn(box), bbox: box };
        keepDraft();
        drawPanel();
        drawBoxes();
        activate(cell.k, cell.field, true);
        return;
      }
      const area = ([x0, y0, x1, y1]) => (x1 - x0) * (y1 - y0);
      const hit = boxed()
        .filter(([, , b]) => from[0] >= b[0] && from[0] <= b[2] && from[1] >= b[1] && from[1] <= b[3])
        .sort((a, b) => area(a[2]) - area(b[2]) || (b[0] === active?.k) - (a[0] === active?.k))[0];
      if (hit) activate(hit[0], hit[1], true);
    };
    sheet.addEventListener("pointermove", move);
    sheet.addEventListener("pointerup", end);
    sheet.addEventListener("pointercancel", end);
  }
  const textIn = ([x0, y0, x1, y1]) => words
    .filter((w) => w.x * data.width >= x0 && w.x * data.width <= x1 && w.y * data.height >= y0 && w.y * data.height <= y1)
    .map((w) => w.text).join(" ").replace(/\s+/g, " ").trim().slice(0, 300);

  // ---------------------------------------------------------------- campos
  function fieldsShown() {
    const found = new Set([...columns, ...rows.flatMap((row) => Object.keys(row))]);
    return [...FIXED, ...OPTIONAL.filter((f) => found.has(f)), ...[...found].filter((f) => !HEADS[f])];
  }
  // Blocos do painel: um por quadro da nota ("g.emitente") e um por item ("0", "1"…).
  const isDoc = (k) => k.startsWith("g.");
  const rowOf = (k) => (isDoc(k) ? doc : rows[Number(k)]);
  function blocks() {
    const known = (f) => GROUPS.find((g) => g.heads[baseOf(f)])?.name ?? "outros";
    const extra = Object.keys(doc).filter((f) => !DOC_HEADS[f]);
    const groups = !has("doc") ? [] : GROUPS.map((g) => {
      const mine = extra.filter((f) => known(f) === g.name);
      const fields = [...Object.keys(g.heads).flatMap((f) => [f, ...mine.filter((x) => baseOf(x) === f)]), ...(g.name === "outros" ? mine : [])];
      return { k: `g.${g.name}`, title: g.title, row: doc, fields, rare: g.rare && !fields.some((f) => doc[f]?.text) };
    });
    const shown = fieldsShown();
    const items = !has("rows") ? [] : rows.map((row, i) => ({ k: String(i), title: `Item ${i + 1}`, row, fields: shown }));
    return [...groups, ...items];
  }
  const cells = () => blocks().flatMap((b) => b.fields.map((f) => [b.k, f, b.row[f]?.text, b.rare]));
  const boxed = () => blocks().flatMap((b) => b.fields.filter((f) => b.row[f]?.bbox).map((f) => [b.k, f, b.row[f].bbox]));
  const inputOf = (k, field) => panel.querySelector(`.it-in[data-cell="${k}:${field}"]`);
  const leftText = (b) => {
    const n = b.fields.filter((f) => !b.row[f]?.text).length;
    return n && n === b.fields.length && isDoc(b.k) ? "nada lido" : n ? `${n} ${n === 1 ? "vazio" : "vazios"}` : b.fields.length ? "completo" : "";
  };

  function activate(k, field, focus) {
    const other = active?.k !== k;
    active = { k, field };
    if (other) { naming = false; drawPanel(); drawBoxes(); }
    drawTip();
    highlight(undefined, true);
    if (!focus) return;
    const input = inputOf(k, field);
    input?.focus({ preventScroll: true });
    input?.closest(".it-field").scrollIntoView({ block: "nearest" });
  }
  function nextEmpty() {
    const all = cells(), from = all.findIndex(([k, f]) => k === active.k && f === active.field);
    const next = all.slice(from + 1).find(([k, , text, rare]) => !text && (!rare || k === active.k));
    if (next) activate(next[0], next[1], true);
    else panel.querySelector("#it-send").focus();
  }
  function keepDraft(which = [isDoc(active?.k ?? "") ? "doc" : "rows"]) {
    const all = { rows, doc };
    drafts.set(note.id, { ...drafts.get(note.id), ...Object.fromEntries(which.map((p) => [p, all[p]])) });
    persistDrafts();
    drawSum();
    const undo = panel.querySelector("#it-undo");
    if (undo) undo.hidden = false;
  }
  function drawSum() {
    const el = panel.querySelector(".it-sum");
    if (!el) return;
    const sum = has("rows") ? rows.map((r) => toNumber(r.vtotal?.text)).filter((v) => v != null).reduce((a, b) => a + b, 0) : toNumber(doc.total_vnf?.text);
    const same = note.value != null && sum != null && Math.abs(sum - note.value) < 0.021;
    el.textContent = `${has("rows") ? "Soma dos itens" : "Total da nota"} ${money(sum)} · Câmara ${money(note.value)}`;
    el.classList.toggle("is-ok", same);
  }

  function drawPanel() {
    const scroll = panel.querySelector(".it-scroll")?.scrollTop ?? 0;
    const edit = canEdit(), shown = fieldsShown();
    const reasons = has("rows") && !annotated.get(note.id)?.item_rows ? note.reasons : [];
    const field = (row, k, f, n) => {
      const c = row[f], id = `it-f${n}`;
      const attrs = `id="${id}" class="it-in" data-cell="${esc(`${k}:${f}`)}" maxlength="300" autocomplete="off" ${edit ? "" : "readonly"}`;
      return `<div class="it-field ${c?.text ? "" : "is-empty"}" data-cell="${esc(`${k}:${f}`)}"><label for="${id}">${esc(headOf(f))}</label>
        ${WIDE.has(baseOf(f)) ? `<textarea rows="2" ${attrs}>${esc(c?.text ?? "")}</textarea>` : `<input ${attrs} value="${esc(c?.text ?? "")}">`}
        ${edit && c?.bbox ? `<button class="link" data-unmark="${esc(f)}" title="Apagar a marcação na nota">marcado ×</button>`
          : edit && !(isDoc(k) ? DOC_HEADS[f] : FIXED.includes(f)) && !c?.text ? `<button class="link" data-drop="${esc(f)}">tirar</button>` : ""}</div>`;
    };
    const more = (inDoc) => `<div class="it-morefields">${inDoc ? "" : `<span class="small muted">Outro campo:</span>`}
      ${(inDoc ? [] : OPTIONAL).filter((f) => !shown.includes(f)).map((f) => `<button class="btn" data-column="${f}">+ ${HEADS[f]}</button>`).join("")}
      ${naming ? `<form class="it-newcol"><input maxlength="40" pattern="[\\p{L}\\p{N}][\\p{L}\\p{N} .%\\/\\(\\)\\-]*" title="Letras, números, espaço e . % / ( ) -" placeholder="Nome do campo" aria-label="Nome do novo campo" required><button class="btn">Criar</button></form>`
        : `<button class="btn" data-newcol>+ Criar campo</button>`}</div>`;
    const block = (b) => {
      const isOpen = b.k === active?.k, inDoc = isDoc(b.k);
      const summary = inDoc ? b.fields.map((f) => b.row[f]?.text).find(Boolean) : b.row.descricao?.text || b.row.codigo?.text;
      return `<div class="it-item ${isOpen ? "is-open" : ""}"><div class="it-itemhead"><button data-block="${b.k}" aria-expanded="${isOpen}"><b>${b.title}</b>
          <span>${isOpen ? "" : esc(summary || "")}</span><small data-left="${b.k}">${leftText(b)}</small></button>
          ${edit && isOpen && !inDoc ? `<button class="link" data-remove="${b.k}">Remover</button>` : ""}</div>
        ${isOpen ? `<div class="it-fields">${b.fields.map((f, n) => field(b.row, b.k, f, n)).join("")}${edit && (!inDoc || b.k === "g.outros") ? more(inDoc) : ""}</div>` : ""}</div>`;
    };
    panel.innerHTML = `<div class="it-head"><h2>${esc(note.supplier || "Sem fornecedor")}</h2>
        <p class="small muted">Nota ${esc(note.id)} · ${stateOf(note)} · <a href="${esc(note.url)}" target="_blank" rel="noopener">abrir PDF</a></p></div>
      <div class="it-scroll">
        ${edit ? "" : `<form class="it-login"><b>Entre para anotar</b>
          <label>Seu nome ou apelido<input name="user" value="${esc(user)}" autocomplete="username" minlength="2" maxlength="40" required></label>
          <label>Senha<input name="password" type="password" autocomplete="current-password" required></label>
          <button class="btn btn--primary" type="submit">Entrar</button><p class="small it-loginmsg" role="alert"></p>
          <p class="muted small">O nome fica gravado junto da anotação, no repositório público do projeto.</p></form>`}
        ${reasons.length ? `<p class="it-why small"><b>Conferir:</b> ${reasons.map((r) => esc(REASONS[r])).join("; ")}.</p>` : ""}
        ${data.rows.length || !has("rows") ? "" : `<p class="it-why small">O modelo não leu nenhum item. Se a nota não tiver produtos nesta página, submeta vazia.</p>`}
        ${blocks().map(block).join("")}
        ${edit && has("rows") ? `<button class="btn it-add" id="it-add">+ Adicionar item</button>` : ""}
      </div>
      <div class="it-foot"><p class="it-sum small"></p>${edit ? `<button class="btn btn--primary" id="it-send">Submeter e ir para a próxima</button>
        <div class="it-footline small muted"><span>Anotando como ${esc(user)}. <button class="link" id="it-logout">Trocar</button></span>
          <button class="link" id="it-undo" ${isDraft(note.id) ? "" : "hidden"}>Desfazer alterações</button></div>
        <p class="small muted it-keys"><kbd>Enter</kbd> próximo campo vazio · <kbd>Ctrl</kbd>+<kbd>Enter</kbd> submeter</p>` : ""}</div>`;
    panel.querySelector(".it-scroll").scrollTop = scroll;
    drawSum();
    drawTip();
    highlight();
    if (naming) panel.querySelector(".it-newcol input").focus();
  }

  function addColumn(raw) {
    const name = raw.replace(/\s+/g, " ").trim();
    naming = false;
    if (!name) return;
    if (isDoc(active.k)) {
      const known = Object.keys(doc).find((f) => fold(f) === fold(name)) ?? name;
      doc[known] ??= { text: "", bbox: null };
      const { k } = blocks().find((b) => b.fields.includes(known));
      active = { k, field: known };
      drawPanel();
      activate(k, known, true);
      return;
    }
    const same = [...new Set([...fieldsShown(), ...OPTIONAL])].find((f) => fold(f) === fold(name) || fold(headOf(f)) === fold(name)) ?? name;
    if (!fieldsShown().includes(same)) { columns.push(same); writeJson(COLUMNS_KEY, columns); }
    drawPanel();
    activate(active.k, same, true);
  }

  // ---------------------------------------------------------------- eventos do painel
  panel.addEventListener("focusin", (e) => {
    const key = e.target.classList.contains("it-in") && e.target.dataset.cell;
    if (!key || key === keyOf(active)) return;
    const cut = key.indexOf(":");
    activate(key.slice(0, cut), key.slice(cut + 1));
  });
  panel.addEventListener("input", (e) => {
    if (!e.target.classList.contains("it-in") || !active) return;
    const row = rowOf(active.k), bbox = row[active.field]?.bbox ?? null, text = e.target.value.replace(/\n/g, " ");
    if (text || bbox || (isDoc(active.k) && !DOC_HEADS[active.field])) row[active.field] = { text, bbox };
    else delete row[active.field];
    e.target.closest(".it-field").classList.toggle("is-empty", !text);
    panel.querySelector(`[data-left="${active.k}"]`).textContent = leftText(blocks().find((b) => b.k === active.k));
    keepDraft();
  });
  panel.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.closest("form")) return;
    const d = b.dataset;
    if (d.block) {
      const { k, row, fields } = blocks().find((x) => x.k === d.block);
      const field = fields.find((f) => !row[f]?.text) ?? fields[0];
      if (field) activate(k, field, canEdit());
      else { active = { k, field: "" }; naming = canEdit(); drawPanel(); drawBoxes(); } // "Outros campos" ainda vazio
    }
    else if (d.unmark) removeBox(d.unmark);
    else if (d.column) addColumn(d.column);
    else if ("newcol" in d) { naming = true; drawPanel(); }
    else if (d.drop && isDoc(active.k)) {
      delete doc[d.drop];
      keepDraft();
      start();
    } else if (d.drop) {
      columns = columns.filter((f) => f !== d.drop);
      writeJson(COLUMNS_KEY, columns);
      for (const row of rows) if (!row[d.drop]?.text) delete row[d.drop];
      if (active.field === d.drop) active.field = FIXED[0];
      drawPanel();
      drawBoxes();
    } else if (d.remove) {
      rows.splice(Number(d.remove), 1);
      keepDraft(["rows"]);
      start();
    } else if (b.id === "it-add") {
      rows.push({});
      keepDraft(["rows"]);
      activate(String(rows.length - 1), FIXED[0], true);
    } else if (b.id === "it-undo") {
      dropDraft(note.id, MODES[mode][1]);
      useDraft();
      start();
      drawList();
    } else if (b.id === "it-logout") { writePassword(null); drawPanel(); }
    else if (b.id === "it-send") send();
  });
  panel.addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    if (form.classList.contains("it-newcol")) { addColumn(form.querySelector("input").value); return; }
    const name = form.elements.user.value.trim(), password = form.elements.password.value;
    const button = form.querySelector("button");
    button.disabled = true;
    const result = await post({ login: true, user: name, password });
    if (signal.aborted) return;
    button.disabled = false;
    if (result.error) { form.querySelector(".it-loginmsg").textContent = result.error; return; }
    user = result.user;
    writeJson(USER_KEY, user);
    writePassword(password);
    if (data) start(true);
  });
  function removeBox(field = active?.field) {
    const row = active && rowOf(active.k), cell = row?.[field];
    if (!cell?.bbox) return;
    if (cell.text) cell.bbox = null;
    else delete row[field];
    active.field = field;
    keepDraft();
    drawPanel();
    drawBoxes();
  }

  // Põe na fila e já abre a próxima; o rascunho só some depois que o git confirmou.
  function send() {
    const password = readPassword();
    if (!password) { drawPanel(); return; }
    const target = note, which = MODES[mode][1], all = { rows, doc };
    const sent = Object.fromEntries(which.map((p) => [p, toPayload[p](all[p])]));
    const request = { password, user, id: target.id, width: data.width, height: data.height, ...sent };
    keepDraft(which);
    failures.delete(target.id);
    sending++;
    queue = queue.then(() => post(request)).then((result) => {
      sending--;
      if (result.error) failures.set(target.id, result.error);
      else {
        annotated.set(target.id, { ...annotated.get(target.id), ...result.saved });
        const now = drafts.get(target.id) ?? {};
        dropDraft(target.id, which.filter((p) => now[p] && JSON.stringify(toPayload[p](now[p])) === JSON.stringify(sent[p])));
      }
      if (signal.aborted) return;
      drawNet(result.error ? "" : `Nota ${target.id} gravada (${result.commit.slice(0, 7)}).`);
      drawStatus();
      drawList();
      if (note === target && !result.error) { data = withSaved(data, result.saved); drawPanel(); }
      else if (!canEdit() && data) drawPanel(); // senha recusada: pede de novo
    });
    drawNet();
    focusNext = true;
    if (list[position + 1]) go(position + 1);
    else drawTip("Era a última nota desta lista.");
  }
  function dropDraft(id, which) {
    const left = Object.fromEntries(Object.entries(drafts.get(id) ?? {}).filter(([p]) => !which.includes(p)));
    if (Object.keys(left).length) drafts.set(id, left);
    else drafts.delete(id);
    persistDrafts();
  }
  function drawNet(done = "") {
    const failed = [...failures].map(([id, error]) => `<span class="it-fail">Nota <a href="#/itens/${DRAFTS}/${esc(id)}">${esc(id)}</a> não foi gravada: ${esc(error)} O rascunho está guardado.</span>`);
    $(".it-net").innerHTML = [sending ? `Gravando ${sending} ${sending === 1 ? "nota" : "notas"}…` : esc(done), ...failed].filter(Boolean).join(" ");
  }

  function downloadList() {
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = list.map((n) => [n.id, isDone(n.id) ? "anotada" : n.status, n.n, q(n.supplier), n.value ?? "", q(n.reasons.join(";")), n.url].join(","));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([`\ufeffdoc_id,situacao,itens,fornecedor,valor_camara,motivos,link_documento\n${lines.join("\n")}\n`], { type: "text/csv" }));
    a.download = `itens_${status || "todas"}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  app.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => {
    if (!index || b.dataset.mode === mode) return;
    mode = b.dataset.mode;
    app.querySelectorAll("[data-mode]").forEach((x) => x.setAttribute("aria-checked", x === b));
    if (!has("rows") && CHIPS[status]) status = "";
    filter(note?.id);
  }));
  listBox.addEventListener("click", (e) => { const b = e.target.closest("[data-go]"); if (b) go(Number(b.dataset.go)); });
  app.querySelectorAll("[data-zoom]").forEach((b) => b.addEventListener("click", () => {
    zoom = Math.min(3, Math.max(0.5, zoom + Number(b.dataset.zoom) * 0.25));
    writeJson(ZOOM_KEY, zoom);
    const sheet = pageBox.querySelector(".it-sheet");
    if (sheet) sheet.style.width = `${zoom * 100}%`;
    highlight(undefined, true);
  }));
  $("#it-status").addEventListener("change", (e) => { status = e.target.value; if (index) filter(); });
  $("#it-model").addEventListener("change", (e) => { model = e.target.value; if (index) filter(); });
  let wait;
  $("#it-find").addEventListener("input", (e) => { clearTimeout(wait); wait = setTimeout(() => { query = fold(e.target.value.trim()); if (index) filter(); }, 250); });
  $("#it-csv").addEventListener("click", () => { if (index) downloadList(); });
  const onKey = (e) => {
    if (!data) return;
    const field = e.target.classList?.contains("it-in"), typing = e.target.closest?.("input, select, textarea");
    if (e.key === "Escape" && naming) { naming = false; drawPanel(); return; }
    if (canEdit() && active && e.key === "Enter") {
      if (e.ctrlKey || e.metaKey) { e.preventDefault(); send(); return; }
      if (field) { e.preventDefault(); nextEmpty(); return; }
      if (!e.target.closest?.("button, a, form, input, select")) { e.preventDefault(); activate(active.k, active.field, true); return; }
    }
    if (field && e.key === "Escape") { e.target.blur(); return; }
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (canEdit() && (e.key === "Delete" || e.key === "Backspace")) { e.preventDefault(); removeBox(); }
    else if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); go(position + 1); }
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); go(position - 1); }
  };
  document.addEventListener("keydown", onKey);
  drawNet();

  Promise.all([
    loadIndex(),
    fetch("api/itens", { signal, cache: "no-store" }).then((r) => (r.ok ? r.json() : { annotations: [] })).catch(() => ({ annotations: [] })),
  ]).then(([x, saved]) => {
    if (signal.aborted) return;
    index = x;
    for (const r of saved.annotations) annotated.set(r.doc_id, r);
    filter(idArg);
  }).catch((err) => { if (!signal.aborted) pageBox.innerHTML = `<div class="notice">${esc(err.message)}</div>`; });

  return () => { abort.abort(); turn++; clearTimeout(wait); document.removeEventListener("keydown", onKey); };
}
