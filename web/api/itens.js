// Itens anotados no site, gravados direto no git: cada envio é um commit que acrescenta uma linha a
// data/labeling/itens_site.jsonl, no formato de `item_rows` e `doc_fields` das predições (label, text, bbox_2d em
// pixels da página 1). A linha traz só a parte anotada; de cada parte vale a última linha da nota.
import { Conflict, LIST_HEADERS, reply, RETRIES, samePassword, storeFor } from "./labels.js";

export const FIELDS = ["codigo", "descricao", "ncm", "cst", "cfop", "unidade", "qtd", "vunit", "vtotal",
  "bc_icms", "vicms", "aliq_icms", "vipi", "aliq_ipi", "bc_icms_st", "vicms_st", "vdesc", "vtrib"];
export const MAX_CUSTOM = 20; // colunas criadas por quem anota, gravadas com o nome digitado
const CUSTOM = /^[\p{L}\p{N}][\p{L}\p{N} .%/()-]{0,39}$/u;
export const MAX_ROWS = 200;
export const MAX_TEXT = 300;
const MAX_SIDE = 20000;
const pathOf = (env) => env.ITEMS_LOG_PATH || "data/labeling/itens_site.jsonl";
export const MAX_DOC = 150;
const DOC_LABEL = /^[\p{L}\p{N}][\p{L}\p{N}_ .%/()-]{0,59}$/u; // nomes de src/dados/gvqa/schema.py ou criados no site
const USER = /^[\p{L}\p{N} ._-]{2,40}$/u;
const side = (n) => Number.isInteger(n) && n > 0 && n <= MAX_SIDE;

// Devolve { error } ou { record } já limpo (só o que o formato prevê).
export function parseAnnotation(body) {
  const { id, width, height, rows, doc } = body ?? {};
  if (typeof id !== "string" || !/^[0-9]{1,12}$/.test(id)) return { error: "Documento inválido." };
  if (!side(width) || !side(height)) return { error: "Tamanho da página inválido." };
  if (rows === undefined && doc === undefined) return { error: "Nada para gravar." };
  const record = { doc_id: id, image_width: width, image_height: height };
  const custom = new Set();
  const itemLabel = (label) => {
    if (FIELDS.includes(label)) return null;
    if (!CUSTOM.test(label)) return "Campo inválido.";
    custom.add(label);
    return custom.size > MAX_CUSTOM ? `No máximo ${MAX_CUSTOM} colunas novas por nota.` : null;
  };
  if (rows !== undefined) {
    if (!Array.isArray(rows) || rows.length > MAX_ROWS) return { error: `No máximo ${MAX_ROWS} itens por nota.` };
    record.item_rows = [];
    for (const row of rows) {
      const { error, fields } = parseFields(row, width, height, itemLabel);
      if (error) return { error };
      if (fields.length) record.item_rows.push({ item: record.item_rows.length + 1, fields });
    }
  }
  if (doc !== undefined) {
    if (!Array.isArray(doc) || doc.length > MAX_DOC) return { error: `No máximo ${MAX_DOC} campos por nota.` };
    const { error, fields } = parseFields(doc, width, height, (label) => (DOC_LABEL.test(label) ? null : "Campo inválido."));
    if (error) return { error };
    record.doc_fields = fields;
  }
  return { record };
}

function parseFields(list, width, height, checkLabel) {
  if (!Array.isArray(list)) return { error: "Item inválido." };
  const seen = new Set();
  const fields = [];
  for (const f of list) {
    if (typeof f?.label !== "string" || f.label !== f.label.trim()) return { error: "Campo inválido." };
    const error = checkLabel(f.label);
    if (error) return { error };
    if (seen.has(f.label)) return { error: "Campo repetido." };
    seen.add(f.label);
    if (typeof f.text !== "string" || f.text.length > MAX_TEXT) return { error: `Texto inválido em ${f.label}.` };
    const text = f.text.replace(/\s+/g, " ").trim();
    if (!text) continue;
    const field = { label: f.label, text };
    if (f.bbox != null) {
      const b = f.bbox;
      const ok = Array.isArray(b) && b.length === 4 && b.every((n) => Number.isInteger(n) && n >= 0)
        && b[0] < b[2] && b[1] < b[3] && b[2] <= width && b[3] <= height;
      if (!ok) return { error: `Marcação inválida em ${f.label}.` };
      field.bbox_2d = b;
    }
    fields.push(field);
  }
  return { fields };
}

export function latest(text) {
  const byDoc = new Map();
  for (const line of (text ?? "").split("\n")) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      byDoc.set(r.doc_id, { ...byDoc.get(r.doc_id), ...r });
    } catch { /* linha estragada à mão não derruba as outras */ }
  }
  return [...byDoc.values()];
}

export async function saveItems(request, env, store, now = Date.now) {
  if (!env.EDITOR_PASSWORD) return reply(503, { error: "A edição está desligada neste ambiente." });
  if (!store) return reply(503, { error: "Gravação no git não configurada (GITHUB_TOKEN/GITHUB_REPO)." });
  let body;
  try { body = await request.json(); } catch { return reply(400, { error: "Corpo inválido." }); }
  if (typeof body?.password !== "string" || !samePassword(body.password, env.EDITOR_PASSWORD)) {
    return reply(401, { error: "Senha incorreta." });
  }
  const user = typeof body.user === "string" ? body.user.trim() : "";
  if (!USER.test(user)) return reply(400, { error: "Informe seu nome ou apelido (2 a 40 letras ou números)." });
  if (body.login === true) return reply(200, { user });
  const { error, record } = parseAnnotation(body);
  if (error) return reply(400, { error });
  const path = pathOf(env);
  const saved = { ts: now(), user, ...record };
  for (let attempt = 1; ; attempt++) {
    try {
      const parent = await store.head();
      const text = (await store.read(path, parent)) ?? "";
      const base = text && !text.endsWith("\n") ? `${text}\n` : text;
      const [tree, sha] = await Promise.all([store.treeOf(parent), store.blob(`${base}${JSON.stringify(saved)}\n`)]);
      const n = saved.item_rows?.length;
      const what = [saved.item_rows && `itens (${n})`, saved.doc_fields && `demais infos (${saved.doc_fields.length})`].filter(Boolean).join(" e ");
      const commit = await store.commit(
        `rotulagem(site): nota ${saved.doc_id}, ${what}`,
        await store.tree(tree, [{ path, sha }]), parent,
      );
      await store.advance(commit);
      return reply(201, { commit, saved: record });
    } catch (err) {
      if (err instanceof Conflict && attempt < RETRIES) continue;
      console.error(err);
      return reply(err instanceof Conflict ? 409 : 502, { error: "Não foi possível gravar no git. Tente de novo." });
    }
  }
}

export async function listItems(env, store) {
  if (!store) return reply(200, { annotations: [] });
  try {
    const saved = latest(await store.read(pathOf(env), await store.head()));
    return reply(200, { annotations: saved.map(({ user, ...rest }) => rest) }, LIST_HEADERS); // sem quem anotou
  } catch (err) {
    console.error(err);
    return reply(502, { error: "Não foi possível ler as anotações." });
  }
}

export const GET = () => listItems(process.env, storeFor(process.env));
export const POST = (request) => saveItems(request, process.env, storeFor(process.env));
