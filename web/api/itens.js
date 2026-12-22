// Itens anotados no site, gravados direto no git: cada envio é um commit que acrescenta uma linha a
// data/labeling/itens_site.jsonl, no formato de `item_rows` das predições (label, text, bbox_2d em pixels da
// página 1). A nota pode ter várias linhas; vale a última.
import { Conflict, LIST_HEADERS, reply, RETRIES, samePassword, storeFor } from "./labels.js";

export const FIELDS = ["codigo", "descricao", "ncm", "cst", "cfop", "unidade", "qtd", "vunit", "vtotal",
  "bc_icms", "vicms", "aliq_icms", "vipi", "aliq_ipi", "bc_icms_st", "vicms_st", "vdesc", "vtrib"];
export const MAX_CUSTOM = 20; // colunas criadas por quem anota, gravadas com o nome digitado
const CUSTOM = /^[\p{L}\p{N}][\p{L}\p{N} .%/()-]{0,39}$/u;
export const MAX_ROWS = 200;
export const MAX_TEXT = 300;
const MAX_SIDE = 20000;
const pathOf = (env) => env.ITEMS_LOG_PATH || "data/labeling/itens_site.jsonl";
const USER = /^[\p{L}\p{N} ._-]{2,40}$/u;
const side = (n) => Number.isInteger(n) && n > 0 && n <= MAX_SIDE;

// Devolve { error } ou { record } já limpo (só o que o formato prevê).
export function parseAnnotation(body) {
  const { id, width, height, rows } = body ?? {};
  if (typeof id !== "string" || !/^[0-9]{1,12}$/.test(id)) return { error: "Documento inválido." };
  if (!side(width) || !side(height)) return { error: "Tamanho da página inválido." };
  if (!Array.isArray(rows) || rows.length > MAX_ROWS) return { error: `No máximo ${MAX_ROWS} itens por nota.` };
  const itemRows = [];
  const custom = new Set();
  for (const row of rows) {
    if (!Array.isArray(row)) return { error: "Item inválido." };
    const seen = new Set();
    const fields = [];
    for (const f of row) {
      const known = FIELDS.includes(f?.label);
      if (!known && (typeof f?.label !== "string" || !CUSTOM.test(f.label) || f.label !== f.label.trim())) return { error: "Campo inválido." };
      if (seen.has(f.label)) return { error: "Campo repetido." };
      seen.add(f.label);
      if (!known) custom.add(f.label);
      if (custom.size > MAX_CUSTOM) return { error: `No máximo ${MAX_CUSTOM} colunas novas por nota.` };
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
    if (fields.length) itemRows.push({ item: itemRows.length + 1, fields });
  }
  return { record: { doc_id: id, image_width: width, image_height: height, item_rows: itemRows } };
}

export function latest(text) {
  const byDoc = new Map();
  for (const line of (text ?? "").split("\n")) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      byDoc.set(r.doc_id, r);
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
      const n = saved.item_rows.length;
      const commit = await store.commit(
        `rotulagem(site): itens da nota ${saved.doc_id} (${n} ${n === 1 ? "item" : "itens"})`,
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
