// Campos das notas: lista, página 1 do PDF e tabelas dos campos, lado a lado. Rotula-se só os itens (padrão), só as
// demais infos ou tudo; cada parte é gravada e contada em separado. Quem entra com nome e senha arrasta na nota para
// marcar o campo ativo, confere o texto na célula e submete; api/itens grava no git em segundo plano.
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
  codigo: "Código", descricao: "Descrição", ncm: "NCM", cst: "CST", cfop: "CFOP", unidade: "Unid.", qtd: "Qtd",
  vunit: "Unitário", vtotal: "Total", bc_icms: "BC ICMS", vicms: "ICMS", vipi: "IPI",
  aliq_icms: "% ICMS", aliq_ipi: "% IPI",
  vdesc: "Desconto", bc_icms_st: "BC ICMS ST", vicms_st: "Valor ICMS ST", vtrib: "Valor tributos",
};
const FIXED = Object.keys(HEADS).slice(0, 14), OPTIONAL = Object.keys(HEADS).slice(14); // opcionais entram por botão
const COLUMNS_KEY = "ceap-itens-colunas"; // campos que esta pessoa acrescentou e que seguem de uma nota para a outra
const ZOOM_KEY = "ceap-itens-zoom";
const LIST_KEY = "ceap-itens-sem-lista";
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
let saving = 0;
const persistDrafts = () => { clearTimeout(saving); writeJson(DRAFTS_KEY, [...drafts]); };
window.addEventListener("pagehide", persistDrafts);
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
  if (pages.size > 5) pages.delete(pages.keys().next().value);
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
let officialPromise = null; // [cnpj, emissão] da Câmara, na ordem do índice
const loadOfficial = () => (officialPromise ??= fetchJsonGz("data/itens/oficial.json.gz").catch((err) => { officialPromise = null; throw err; }));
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
  let index = null, list = [], position = 0, note = null, data = null, rows = [], doc = {}, words = [], official = null;
  let active = null, naming = "", opened = new Set(), turn = 0, zoom = readJson(ZOOM_KEY, 1), focusNext = false, touched = false;
  let status = statusArg && LABELS[statusArg] ? statusArg : "", model = "", query = "";
  let user = readJson(USER_KEY, ""), columns = readJson(COLUMNS_KEY, []);
  const canEdit = () => Boolean(user && readPassword());

  app.innerHTML = `<div class="it-app">
    <aside class="it-side"><div class="it-filters"><h1>Campos das notas</h1>
        <input type="search" id="it-find" placeholder="Fornecedor ou nº do documento" aria-label="Buscar">
        <select id="it-status" aria-label="Situação"></select>
        <select id="it-model" aria-label="Modelo da nota"><option value="">Todos os modelos</option><option value="55">Modelo 55 (DANFE)</option><option value="65">Modelo 65 (NFC-e)</option><option value="-">Sem chave legível</option></select>
        <div class="it-count"><span id="it-total"></span><button class="link" id="it-csv" type="button">Baixar CSV</button></div>
      </div><div class="it-list"></div></aside>
    <section class="it-view" aria-label="Nota"><div class="it-tools">
        <button class="btn" id="it-side" type="button"></button>
        <div class="segmented it-modes" role="radiogroup" aria-label="O que rotular">${Object.entries(MODES).map(([k, [name]]) => `<button role="radio" data-mode="${k}" aria-checked="${k === mode}">${name}</button>`).join("")}</div>
        <span id="it-tip"></span><button class="link" id="it-unmark" hidden>Apagar marcação</button>
        <span id="it-pages" class="muted"></span>
        <span class="it-zoom"><button class="btn" data-zoom="-1" aria-label="Diminuir">−</button><button class="btn" data-zoom="1" aria-label="Aumentar">+</button></span></div>
      <div class="it-page"><p class="it-wait">Carregando notas…</p></div></section>
    <section class="it-panel" aria-label="Campos"><div class="it-scroll"></div><div class="it-foot"></div></section></div>`;
  const $ = (s) => app.querySelector(s);
  const panel = $(".it-scroll"), foot = $(".it-foot"), pageBox = $(".it-page"), listBox = $(".it-list");

  // ---------------------------------------------------------------- lista
  const has = (part) => MODES[mode][1].includes(part);
  const isDone = (id) => MODES[mode][1].every((p) => annotated.get(id)?.[SAVED[p]]);
  const isDraft = (id) => MODES[mode][1].some((p) => drafts.get(id)?.[p]);
  const inStatus = (n, s) => !s || (s === ANNOTATED ? isDone(n.id) : s === DRAFTS ? isDraft(n.id) : n.status === s);
  const inOthers = (n) => (!model || (model === "-" ? !n.model : n.model === model))
    && (!query || n.id.startsWith(query) || n.key.includes(query));
  function drawStatus() {
    const count = { "": 0, [ANNOTATED]: 0, [DRAFTS]: 0 };
    const picked = [];
    for (const n of index.notes) {
      if (!inOthers(n)) continue;
      count[""]++;
      count[n.status] = (count[n.status] ?? 0) + 1;
      if (annotated.has(n.id) && isDone(n.id)) count[ANNOTATED]++;
      if (drafts.has(n.id) && isDraft(n.id)) count[DRAFTS]++;
      if (inStatus(n, status)) picked.push(n);
    }
    $("#it-status").innerHTML = [["", "Todas as situações"], ...Object.entries(LABELS).filter(([k]) => has("rows") || !CHIPS[k])]
      .map(([k, v]) => `<option value="${k}" ${k === status ? "selected" : ""}>${v} · ${fmt(count[k] ?? 0)}</option>`).join("");
    return picked;
  }
  function filter(keepId) {
    list = drawStatus();
    position = Math.max(0, list.findIndex((n) => n.id === keepId));
    open();
  }
  const stateOf = (n) => (isDraft(n.id) ? "Rascunho" : isDone(n.id) ? "Anotada" : has("rows") ? CHIPS[n.status] : "Por anotar");
  let listed = "";
  function drawList(force) {
    const size = 50, start = Math.floor(position / size) * size, key = `${start}`;
    $("#it-total").textContent = list.length ? `${fmt(position + 1)} de ${fmt(list.length)} notas` : "0 notas";
    if (force || key !== listed) {
      listed = key;
      listBox.innerHTML = `${start ? `<button class="it-more" data-go="${start - 1}">Anteriores</button>` : ""}
        ${list.slice(start, start + size).map((n, j) => `<button data-go="${start + j}"><b>${esc(n.supplier || "Sem fornecedor")}</b><small class="${isDone(n.id) ? "is-done" : ""}">${esc(n.id)} · ${n.n} ${n.n === 1 ? "item" : "itens"} · ${stateOf(n)}</small></button>`).join("")}
        ${start + size < list.length ? `<button class="it-more" data-go="${start + size}">Próximas</button>` : ""}`;
    }
    listBox.querySelector("[aria-current]")?.removeAttribute("aria-current");
    const on = listBox.querySelector(`[data-go="${position}"]:not(.it-more)`);
    if (!on) return;
    on.setAttribute("aria-current", "true");
    if (on.offsetTop < listBox.scrollTop || on.offsetTop + on.offsetHeight > listBox.scrollTop + listBox.clientHeight) listBox.scrollTop = on.offsetTop - listBox.clientHeight / 3;
  }
  function go(k) { if (list[k]) { position = k; open(); } }

  // ---------------------------------------------------------------- nota
  // Campos e página são buscados ao mesmo tempo; cada um aparece assim que chega.
  async function open() {
    const mine = ++turn, focus = focusNext;
    focusNext = false;
    touched = false;
    active = null;
    naming = "";
    opened = new Set();
    words = [];
    data = null;
    official = null;
    note = list[position] ?? null;
    drawList(true);
    $("#it-pages").textContent = "";
    drawTip();
    foot.innerHTML = "";
    if (!note) { pageBox.innerHTML = ""; panel.innerHTML = `<p>Nenhuma nota com esses filtros.</p>`; return; }
    history.replaceState(null, "", `#/itens/${status || "todas"}/${note.id}`);
    pageBox.innerHTML = `<p class="it-wait">Baixando o PDF da Câmara…</p>`;
    panel.innerHTML = `<h2>${esc(note.supplier || "Sem fornecedor")}</h2><p class="s">Carregando campos…</p>`;
    const page = drawPage(mine);
    try {
      const [loaded, off] = await Promise.all([loadNote(index, note), has("doc") ? loadOfficial().catch(() => null) : null]);
      if (mine !== turn) return;
      data = withSaved(loaded, annotated.get(note.id));
      official = off?.[note.at] ?? null;
      useDraft();
      start(focus);
      showFields();
    } catch (err) {
      if (mine === turn && !signal.aborted) panel.innerHTML = `<p class="er">${esc(err.message)}</p>`;
    }
    await page;
    if (navigator.connection?.saveData) return;
    for (const next of [list[position + 1], list[position + 2]]) { // as duas próximas ficam prontas
      if (mine !== turn || !next) return;
      loadNote(index, next).catch(() => {});
      await renderPage(next).catch(() => {});
    }
  }
  function useDraft() {
    rows = structuredClone(drafts.get(note.id)?.rows ?? data.rows);
    doc = structuredClone(drafts.get(note.id)?.doc ?? data.doc);
  }
  // Começa no primeiro campo vazio, já pronto para marcar.
  function start(focus) {
    if (canEdit() && has("rows") && !rows.length) rows.push({});
    active = null;
    drawPanel();
    const inputs = [...panel.querySelectorAll(".it-in")];
    const first = inputs.find((x) => !x.value) ?? inputs[0];
    if (first) activate(...cellOf(first), focus && canEdit());
    drawBoxes();
  }

  async function drawPage(mine) {
    try {
      if (!pages.has(note.id)) await new Promise((ok) => setTimeout(ok, 60)); // passando rápido, não baixa cada uma
      if (mine !== turn) return;
      const { canvas, words: found, count } = await renderPage(note);
      if (mine !== turn) return;
      $("#it-pages").innerHTML = count > 1 ? `<span title="O modelo só leu a primeira página">Página 1 de ${count}</span>` : "";
      pageBox.innerHTML = `<div class="it-sheet" style="width:${zoom * 100}%"><div class="it-boxes"></div></div>`;
      words = found;
      pageBox.firstElementChild.prepend(canvas);
      pageBox.firstElementChild.addEventListener("pointerdown", startBox);
      drawBoxes();
      showFields();
    } catch {
      if (mine !== turn || signal.aborted) return;
      // sem o desenho não há marcação, mas a nota continua visível aqui e os campos podem ser escritos
      pageBox.innerHTML = `<iframe class="it-frame" src="${esc(note.url)}" title="PDF da nota ${esc(note.id)}"></iframe>`;
      $("#it-pages").textContent = "Marcação indisponível nesta nota: escreva nos campos";
    }
  }
  function showFields() {
    const sheet = pageBox.querySelector(".it-sheet");
    if (!sheet || !data || touched) return;
    const tops = boxed().map(([, , b]) => b[1]);
    pageBox.scrollTop = tops.length ? (Math.min(...tops) / data.height) * sheet.offsetHeight - pageBox.clientHeight / 3 : 0;
  }
  const place = (el, [x0, y0, x1, y1]) => Object.assign(el.style, {
    left: `${(x0 / data.width) * 100}%`, top: `${(y0 / data.height) * 100}%`,
    width: `${((x1 - x0) / data.width) * 100}%`, height: `${((y1 - y0) / data.height) * 100}%`,
  });
  const rowOf = (k) => (k === "d" ? doc : rows[Number(k)]);
  const boxesOf = (k) => Object.entries(rowOf(k)).filter(([, c]) => c.bbox).map(([f, c]) => [k, f, c.bbox]);
  const boxed = () => [...(has("doc") ? boxesOf("d") : []), ...(has("rows") ? rows.flatMap((_, i) => boxesOf(String(i))) : [])];
  function drawBoxes() {
    const layer = pageBox.querySelector(".it-boxes");
    if (!layer || !data) return;
    layer.replaceChildren(...boxed().map(([k, f, bbox]) => {
      const el = document.createElement("div");
      el.className = `it-box${k === "d" ? " is-doc" : ""}`;
      el.dataset.cell = `${k}:${f}`;
      el.title = `${headOf(f)}: ${rowOf(k)[f].text}`;
      place(el, bbox);
      return el;
    }));
    light("is-hi", keyOf(active));
  }

  // ---------------------------------------------------------------- ligação entre célula e marcação
  const keyOf = (c) => (c ? `${c.k}:${c.field}` : "");
  const cellOf = (el) => { const key = el.dataset.cell, cut = key.indexOf(":"); return [key.slice(0, cut), key.slice(cut + 1)]; };
  function light(cls, key, scroll) {
    for (const el of app.querySelectorAll(`.${cls}`)) el.classList.remove(cls);
    if (!key) return;
    for (const el of app.querySelectorAll(`[data-cell="${key}"]`)) {
      el.classList.add(cls);
      if (!scroll || !el.classList.contains("it-box")) continue;
      const v = pageBox.getBoundingClientRect(), r = el.getBoundingClientRect(); // rola só se estiver fora da vista
      const top = r.top < v.top || r.bottom > v.bottom ? r.top - v.top - v.height / 2 : 0;
      const left = r.left < v.left || r.right > v.right ? r.left - v.left - v.width / 2 : 0;
      if (top || left) pageBox.scrollBy({ top, left, behavior: "smooth" });
    }
  }
  function drawTip(text) {
    const edit = canEdit(), cell = active && rowOf(active.k)?.[active.field];
    $("#it-tip").innerHTML = text ?? (!active ? "" : !edit ? "Entre à direita para anotar"
      : `Arraste para marcar <b>${esc(headOf(active.field))}</b>${active.k === "d" ? "" : ` do item ${Number(active.k) + 1}`}`);
    $("#it-unmark").hidden = !edit || !cell?.bbox;
    pageBox.classList.toggle("is-editing", edit);
  }
  const inputOf = (k, field) => panel.querySelector(`.it-in[data-cell="${k}:${field}"]`);
  function activate(k, field, focus) {
    active = { k, field };
    drawTip();
    light("is-hi", keyOf(active), touched || focus);
    if (!focus) return;
    const input = inputOf(k, field);
    input?.focus({ preventScroll: true });
    input?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  function nextEmpty() {
    const inputs = [...panel.querySelectorAll(".it-in")];
    const next = inputs.slice(inputs.indexOf(inputOf(active.k, active.field)) + 1).find((x) => !x.value);
    if (next) activate(...cellOf(next), true);
    else foot.querySelector("#it-send").focus();
  }

  // Arrastar marca o campo ativo; clicar em uma marcação seleciona o campo dela.
  function startBox(e) {
    if (e.button !== 0 || !data) return;
    e.preventDefault();
    touched = true;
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
        const row = cell && rowOf(cell.k), input = cell && inputOf(cell.k, cell.field);
        if (!row || !input) return;
        row[cell.field] = { text: row[cell.field]?.text || textIn(box), bbox: box };
        input.value = row[cell.field].text;
        changed(cell.k);
        drawBoxes();
        activate(cell.k, cell.field, true);
        return;
      }
      const area = ([x0, y0, x1, y1]) => (x1 - x0) * (y1 - y0);
      const hit = boxed().filter(([, , b]) => from[0] >= b[0] && from[0] <= b[2] && from[1] >= b[1] && from[1] <= b[3])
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

  // ---------------------------------------------------------------- painel
  function itemFields() {
    const found = new Set([...columns, ...rows.flatMap((row) => Object.keys(row))]);
    return [...FIXED, ...OPTIONAL.filter((f) => found.has(f)), ...[...found].filter((f) => !HEADS[f])];
  }
  // Quadros que muitas notas não têm só aparecem se o modelo leu algo ou se a pessoa pedir.
  function docGroups() {
    const extra = Object.keys(doc).filter((f) => !DOC_HEADS[f]);
    return GROUPS.map((g) => {
      const fields = Object.keys(g.heads).flatMap((f) => [f, ...extra.filter((x) => baseOf(x) === f)]);
      if (g.name === "outros") fields.push(...extra.filter((x) => !DOC_HEADS[baseOf(x)]));
      return { ...g, fields, shown: g.name === "outros" ? fields.length > 0 : !g.rare || opened.has(g.name) || fields.some((f) => doc[f]) };
    });
  }
  const checkOf = (row) => {
    const [q, u, t] = ["qtd", "vunit", "vtotal"].map((f) => toNumber(row[f]?.text));
    if (q == null || u == null || t == null) return ["v", "—"];
    return Math.abs(q * u - t) <= Math.max(0.02, 0.01 * Math.abs(t)) ? ["ok", "confere"] : ["er", "erro"];
  };
  const agree = (same) => (same == null ? `<td class="v">—</td>` : same ? `<td class="ok">confere</td>` : `<td class="er">difere</td>`);
  const near = (a, b) => (a == null || b == null ? null : Math.abs(a - b) < 0.021);
  function sumText() {
    const sum = rows.map((r) => toNumber(r.vtotal?.text)).filter((v) => v != null).reduce((a, b) => a + b, 0), same = near(sum, note.value);
    return `Soma ${money(sum)} · Câmara ${money(note.value)} · ${same == null ? "sem valor para comparar" : `<span class="${same ? "ok" : "er"}">${same ? "Soma confere" : "Soma difere"}</span>`}`;
  }
  function officialRows() {
    const digits = (s) => String(s ?? "").replace(/\D/g, ""), plain = (s) => fold(s ?? "").replace(/[^a-z0-9]/g, "");
    const [cnpj, date] = official ?? [];
    const name = doc.emit_xNome?.text, a = plain(name), b = plain(note.supplier), day = doc.data_emissao?.text?.match(/(\d{2})\/(\d{2})\/(\d{4})/);
    const lines = [
      ["Fornecedor", name, note.supplier, a && b ? a.includes(b) || b.includes(a) : null],
      ["CNPJ", doc.emit_cnpj_cpf?.text, cnpj, cnpj && doc.emit_cnpj_cpf?.text ? digits(cnpj) === digits(doc.emit_cnpj_cpf.text) : null],
      ["Emissão", doc.data_emissao?.text, date?.split("-").reverse().join("/"), date && day ? `${day[3]}-${day[2]}-${day[1]}` === date : null],
      ["Valor total", doc.total_vnf?.text, money(note.value), near(toNumber(doc.total_vnf?.text), note.value)],
    ];
    return lines.map(([h, x, y, same]) => `<tr><th>${h}</th><td>${esc(x || "—")}</td><td>${esc(y || "—")}</td>${agree(same)}</tr>`).join("");
  }

  function drawPanel() {
    const top = panel.scrollTop, edit = canEdit();
    const area = (k, f, row) => `<textarea class="it-in" rows="1" data-cell="${esc(`${k}:${f}`)}" maxlength="300" placeholder="—" spellcheck="false" aria-label="${esc(headOf(f))}${k === "d" ? "" : ` do item ${Number(k) + 1}`}" ${edit ? "" : "readonly"}>${esc(row[f]?.text ?? "")}</textarea>`;
    const cell = (k, f, row) => `<td data-cell="${esc(`${k}:${f}`)}" class="c-${HEADS[f] ? f : "x"}">${area(k, f, row)}</td>`;
    const adder = (kind, first, options) => (!edit ? "" : naming === kind
      ? `<form class="it-newcol"><input maxlength="40" pattern="[\\p{L}\\p{N}][\\p{L}\\p{N} .%\\/\\(\\)\\-]*" title="Letras, números, espaço e . % / ( ) -" placeholder="Nome do campo" aria-label="Nome do novo campo" required><button class="btn">Criar</button></form>`
      : `<select data-add="${kind}" aria-label="${first}"><option value="">${first}</option>${options.map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}<option value="*">Outro, com o nome que eu der…</option></select>`);
    let html = `<h2>${esc(note.supplier || "Sem fornecedor")}</h2>
      <p class="s">Documento ${esc(note.id)} · ${note.model ? `Modelo ${note.model}` : "Sem chave legível"} · ${stateOf(note)} · <a href="${esc(note.url)}" target="_blank" rel="noopener">abrir PDF completo</a></p>`;
    if (!edit) html += `<form class="it-login"><b>Entre para anotar</b>
      <input name="user" value="${esc(user)}" placeholder="Seu nome ou apelido" aria-label="Seu nome ou apelido" autocomplete="username" minlength="2" maxlength="40" required>
      <input name="password" type="password" placeholder="Senha" aria-label="Senha" autocomplete="current-password" required>
      <button class="btn btn--primary" type="submit">Entrar</button><p class="er it-loginmsg" role="alert"></p>
      <p class="s">O nome fica gravado junto da anotação, no repositório público do projeto.</p></form>`;
    if (has("rows")) {
      const fields = itemFields(), custom = (f) => !FIXED.includes(f);
      const reasons = annotated.get(note.id)?.item_rows ? [] : note.reasons;
      html += `<h3>Itens: ${rows.length}</h3><p class="s"><span id="it-sum">${sumText()}</span>${reasons.length ? `<br>Conferir: ${reasons.map((x) => esc(REASONS[x])).join("; ")}.` : ""}
        ${data.rows.length ? "" : "<br>O modelo não leu nenhum item. Se não houver produtos nesta página, submeta vazio."}</p>
        ${rows.length ? `<div class="rol"><table class="it-table"><thead><tr><th>#</th>${fields.map((f) => `<th>${esc(headOf(f))}${edit && custom(f) ? ` <button class="link" data-dropcol="${esc(f)}" aria-label="Tirar a coluna ${esc(headOf(f))}">×</button>` : ""}</th>${f === "vtotal" ? `<th title="Quantidade × unitário = total">Conta</th>` : ""}`).join("")}${edit ? "<th></th>" : ""}</tr></thead>
          <tbody>${rows.map((row, i) => { const [cls, text] = checkOf(row); return `<tr><td>${i + 1}</td>${fields.map((f) => cell(String(i), f, row) + (f === "vtotal" ? `<td data-check="${i}" class="${cls}">${text}</td>` : "")).join("")}${edit ? `<td><button class="link" data-remove="${i}" aria-label="Remover o item ${i + 1}">×</button></td>` : ""}</tr>`; }).join("")}</tbody></table></div>` : ""}
        ${edit ? `<div class="it-adders"><button class="btn" id="it-add">+ Item</button>${adder("item", "+ Coluna", OPTIONAL.filter((f) => !fields.includes(f)).map((f) => [f, HEADS[f]]))}</div>` : ""}`;
    }
    if (has("doc")) {
      const groups = docGroups();
      html += `<h3>Previsto e oficial da Câmara</h3><table><thead><tr><th>Campo</th><th>Previsto</th><th>Câmara</th><th></th></tr></thead><tbody id="it-official">${officialRows()}</tbody></table>
        <h3>Demais campos: ${Object.values(doc).filter((c) => c.text).length}</h3><table class="it-doc"><tbody>${groups.filter((g) => g.shown).map((g) => `<tr class="it-group"><th colspan="2">${g.title}</th></tr>${g.fields.map((f) => `<tr><th>${esc(headOf(f))}${edit && !DOC_HEADS[f] && !doc[f]?.bbox ? ` <button class="link" data-dropdoc="${esc(f)}" aria-label="Tirar ${esc(headOf(f))}">×</button>` : ""}</th>${cell("d", f, doc)}</tr>`).join("")}`).join("")}</tbody></table>
        ${edit ? `<div class="it-adders">${adder("doc", "+ Campo", groups.filter((g) => !g.shown && g.name !== "outros").map((g) => [g.name, g.title]))}</div>` : ""}`;
    }
    panel.innerHTML = html;
    panel.scrollTop = top;
    foot.innerHTML = edit ? `<button class="btn btn--primary" id="it-send">Submeter e ir para a próxima</button>
      <p class="s"><span class="it-net" role="status"></span><span><kbd>Enter</kbd> próximo vazio · <kbd>Ctrl</kbd>+<kbd>Enter</kbd> submeter</span>
      <span>${esc(user)} <button class="link" id="it-logout">trocar</button> <button class="link" id="it-undo" ${isDraft(note.id) ? "" : "hidden"}>desfazer</button></span></p>` : `<p class="s"><span class="it-net" role="status"></span></p>`;
    drawNet();
    light("is-hi", keyOf(active));
    if (naming) panel.querySelector(".it-newcol input").focus();
  }

  // Grava o rascunho e atualiza só o que depende do valor mudado, sem redesenhar o painel.
  function keepDraft(which) {
    const all = { rows, doc };
    drafts.set(note.id, { ...drafts.get(note.id), ...Object.fromEntries(which.map((p) => [p, all[p]])) });
    clearTimeout(saving);
    saving = setTimeout(persistDrafts, 300);
    const undo = foot.querySelector("#it-undo");
    if (undo) undo.hidden = false;
  }
  function changed(k) {
    touched = true;
    keepDraft([k === "d" ? "doc" : "rows"]);
    if (k === "d") { panel.querySelector("#it-official").innerHTML = officialRows(); return; }
    const [cls, text] = checkOf(rows[Number(k)]), check = panel.querySelector(`[data-check="${k}"]`);
    check.className = cls;
    check.textContent = text;
    panel.querySelector("#it-sum").innerHTML = sumText();
  }
  function redraw(k, field, focus) { // depois de mudar linhas ou colunas
    drawPanel();
    drawBoxes();
    const input = inputOf(k, field) ?? panel.querySelector(".it-in");
    if (input) activate(...cellOf(input), focus);
    else active = null;
  }
  function addField(kind, raw) {
    const name = raw.replace(/\s+/g, " ").trim();
    naming = "";
    if (!name) { drawPanel(); return; }
    const match = (names) => names.find((f) => fold(f) === fold(name) || fold(headOf(f)) === fold(name)) ?? name;
    if (kind === "doc") {
      const group = GROUPS.find((g) => g.name === name);
      if (group) { opened.add(name); redraw("d", Object.keys(group.heads)[0], true); return; }
      const label = Object.keys(doc).find((f) => fold(f) === fold(name)) ?? name;
      doc[label] ??= { text: "", bbox: null };
      redraw("d", label, true);
      return;
    }
    const label = match([...new Set([...itemFields(), ...OPTIONAL])]);
    if (!itemFields().includes(label)) { columns.push(label); writeJson(COLUMNS_KEY, columns); }
    const i = active && active.k !== "d" ? active.k : "0";
    if (!rows.length) rows.push({});
    redraw(i, label, true);
  }

  // ---------------------------------------------------------------- eventos do painel
  panel.addEventListener("focusin", (e) => {
    if (!e.target.classList.contains("it-in")) return;
    touched = true;
    if (e.target.dataset.cell !== keyOf(active)) activate(...cellOf(e.target));
  });
  panel.addEventListener("input", (e) => {
    if (!e.target.classList.contains("it-in")) return;
    const [k, field] = cellOf(e.target), row = rowOf(k), bbox = row[field]?.bbox ?? null, text = e.target.value.replace(/\n/g, " ");
    if (text || bbox || (k === "d" && !DOC_HEADS[field])) row[field] = { text, bbox };
    else delete row[field];
    changed(k);
  });
  // Passar o mouse liga célula e marcação, como na primeira versão.
  const hover = (e) => {
    const el = e.target.closest?.("[data-cell]");
    light("is-hover", el?.dataset.cell, Boolean(el) && panel.contains(el));
  };
  panel.addEventListener("mouseover", hover);
  pageBox.addEventListener("mouseover", hover);
  panel.addEventListener("mouseleave", () => light("is-hover"));
  pageBox.addEventListener("mouseleave", () => light("is-hover"));
  panel.addEventListener("change", (e) => {
    const kind = e.target.dataset.add;
    if (!kind) return;
    if (e.target.value === "*") { naming = kind; drawPanel(); }
    else addField(kind, e.target.value);
  });
  panel.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) { e.target.closest("td[data-cell]")?.querySelector(".it-in").focus(); return; }
    const d = b.dataset;
    if (d.remove) {
      rows.splice(Number(d.remove), 1);
      keepDraft(["rows"]);
      redraw("0", FIXED[0]);
    } else if (d.dropcol) {
      columns = columns.filter((f) => f !== d.dropcol);
      writeJson(COLUMNS_KEY, columns);
      if (rows.some((row) => row[d.dropcol])) {
        for (const row of rows) delete row[d.dropcol];
        keepDraft(["rows"]);
      }
      redraw(active?.k ?? "0", active?.field ?? FIXED[0]);
    } else if (d.dropdoc) {
      delete doc[d.dropdoc];
      keepDraft(["doc"]);
      redraw("d", "chave_acesso");
    } else if (b.id === "it-add") {
      rows.push({});
      keepDraft(["rows"]);
      redraw(String(rows.length - 1), FIXED[0], true);
    }
  });
  foot.addEventListener("click", (e) => {
    const id = e.target.closest("button")?.id;
    if (id === "it-send") send();
    else if (id === "it-logout") { writePassword(null); start(); }
    else if (id === "it-undo") {
      dropDraft(note.id, MODES[mode][1]);
      useDraft();
      start();
      drawList(true);
    }
  });
  panel.addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    if (form.classList.contains("it-newcol")) { addField(naming, form.querySelector("input").value); return; }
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
  function removeBox() {
    const row = active && rowOf(active.k), cell = row?.[active.field];
    if (!cell?.bbox) return;
    if (cell.text || (active.k === "d" && !DOC_HEADS[active.field])) cell.bbox = null;
    else delete row[active.field];
    changed(active.k);
    drawBoxes();
    drawTip();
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
      lastSaved = result.error ? "" : `Nota ${target.id} gravada.`;
      drawNet();
      drawStatus();
      drawList(true);
      if (note === target && !result.error) { data = withSaved(data, result.saved); redraw(active?.k, active?.field); }
      else if (!canEdit() && data) start(); // senha recusada: pede de novo
    });
    focusNext = true;
    if (list[position + 1]) go(position + 1);
    else drawTip("Era a última nota desta lista.");
    drawNet();
  }
  function dropDraft(id, which) {
    const left = Object.fromEntries(Object.entries(drafts.get(id) ?? {}).filter(([p]) => !which.includes(p)));
    if (Object.keys(left).length) drafts.set(id, left);
    else drafts.delete(id);
    persistDrafts();
  }
  let lastSaved = "";
  function drawNet() {
    const el = foot.querySelector(".it-net");
    if (!el) return;
    const failed = [...failures].map(([id, error]) => `<span class="er">Nota <a href="#/itens/${DRAFTS}/${esc(id)}">${esc(id)}</a> não foi gravada: ${esc(error)} O rascunho está guardado.</span>`);
    el.innerHTML = [sending ? `Gravando ${sending} ${sending === 1 ? "nota" : "notas"}…` : esc(lastSaved), ...failed].filter(Boolean).join(" ");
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

  // ---------------------------------------------------------------- barra e teclado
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
    light("is-hi", keyOf(active), true);
  }));
  const showList = (hidden) => {
    $(".it-app").classList.toggle("no-list", hidden);
    $("#it-side").textContent = hidden ? "›" : "‹";
    $("#it-side").title = hidden ? "Mostrar a lista de notas" : "Esconder a lista de notas";
    $("#it-side").setAttribute("aria-label", $("#it-side").title);
    $("#it-side").setAttribute("aria-expanded", String(!hidden));
  };
  showList(readJson(LIST_KEY, false));
  $("#it-side").addEventListener("click", () => {
    const hidden = !$(".it-app").classList.contains("no-list");
    writeJson(LIST_KEY, hidden);
    showList(hidden);
    if (!hidden && index) drawList();
  });
  $("#it-unmark").addEventListener("click", removeBox);
  $("#it-status").addEventListener("change", (e) => { status = e.target.value; if (index) filter(); });
  $("#it-model").addEventListener("change", (e) => { model = e.target.value; if (index) filter(); });
  let wait;
  $("#it-find").addEventListener("input", (e) => { clearTimeout(wait); wait = setTimeout(() => { query = fold(e.target.value.trim()); if (index) filter(); }, 200); });
  $("#it-csv").addEventListener("click", () => { if (index) downloadList(); });
  const onKey = (e) => {
    if (!data) return;
    const field = e.target.classList?.contains("it-in"), typing = e.target.closest?.("input, select, textarea:not([readonly])");
    if (e.key === "Escape" && naming) { naming = ""; drawPanel(); return; }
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

  // A lista não espera as anotações, salvo quando o filtro depende delas.
  loadPdfjs().catch(() => {});
  const saved = fetch("api/itens", { signal, cache: "no-store" }).then((r) => (r.ok ? r.json() : { annotations: [] })).catch(() => ({ annotations: [] }))
    .then((x) => { for (const r of x.annotations) annotated.set(r.doc_id, r); });
  loadIndex().then(async (x) => {
    if (status === ANNOTATED) await saved;
    if (signal.aborted) return;
    index = x;
    filter(idArg);
    await saved;
    if (signal.aborted || status === ANNOTATED || !annotated.size) return;
    drawStatus();
    drawList(true);
    if (note && annotated.has(note.id) && !touched && !isDraft(note.id)) open();
  }).catch((err) => { if (!signal.aborted) pageBox.innerHTML = `<p class="it-wait">${esc(err.message)}</p>`; });

  return () => { abort.abort(); turn++; clearTimeout(wait); document.removeEventListener("keydown", onKey); };
}
