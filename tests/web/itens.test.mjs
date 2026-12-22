// Rodar com: node --test tests/web/
import assert from "node:assert/strict";
import { test } from "node:test";
import { latest, listItems, parseAnnotation, saveItems } from "../../web/api/itens.js";
import { Conflict } from "../../web/api/labels.js";

const PATH = "data/labeling/itens_site.jsonl";
const env = { EDITOR_PASSWORD: "senha-de-teste" };
const good = {
  user: "Ana P.", id: "5", width: 1000, height: 1400,
  rows: [[{ label: "descricao", text: "  GASOLINA \n COMUM ", bbox: [10, 20, 200, 40] }, { label: "unidade", text: "LT" }, { label: "ncm", text: " " }], []],
};

function fakeGithub(files = {}, { conflicts = 0 } = {}) {
  const commits = { c0: { files } };
  const blobs = {};
  const state = { head: "c0", n: 0, conflicts };
  return {
    state, commits,
    head: async () => state.head,
    treeOf: async (c) => `t-${c}`,
    read: async (path, ref) => commits[ref].files[path] ?? null,
    blob: async (content) => { const sha = `b${++state.n}`; blobs[sha] = content; return sha; },
    tree: async (base, list) => list,
    commit: async (message, list, parent) => {
      const sha = `c${++state.n}`;
      commits[sha] = { message, files: { ...commits[parent].files, ...Object.fromEntries(list.map((f) => [f.path, blobs[f.sha]])) } };
      return sha;
    },
    advance: async (sha) => {
      if (state.conflicts-- > 0) {
        const other = `x${state.n}`;
        commits[other] = { files: { [PATH]: '{"ts":1,"doc_id":"99","item_rows":[]}\n' } };
        state.head = other;
        throw new Conflict("mudou");
      }
      state.head = sha;
    },
  };
}
const post = (body, password = "senha-de-teste") => new Request("http://x/api/itens", { method: "POST", body: JSON.stringify({ password, ...body }) });
const file = (gh) => gh.commits[gh.state.head].files[PATH];

test("grava no formato das predições: sem campo vazio, sem item vazio, com a marcação", async () => {
  const gh = fakeGithub();
  const response = await saveItems(post(good), env, gh, () => 1234);
  assert.equal(response.status, 201);
  assert.deepEqual(JSON.parse(file(gh)), {
    ts: 1234, user: "Ana P.", doc_id: "5", image_width: 1000, image_height: 1400,
    item_rows: [{ item: 1, fields: [{ label: "descricao", text: "GASOLINA COMUM", bbox_2d: [10, 20, 200, 40] }, { label: "unidade", text: "LT" }] }],
  });
  assert.match(gh.commits[gh.state.head].message, /^rotulagem\(site\): nota 5, itens \(1\)$/);
  assert.ok(!file(gh).includes("senha"));
});

test("acrescenta sem perder o que outra pessoa gravou no meio; vale a última da nota", async () => {
  const gh = fakeGithub({}, { conflicts: 1 });
  assert.equal((await saveItems(post(good), env, gh, () => 2)).status, 201);
  assert.equal((await saveItems(post({ ...good, rows: [] }), env, gh, () => 3)).status, 201);
  assert.equal(file(gh).trim().split("\n").length, 3);
  const { annotations } = await (await listItems(env, gh)).json();
  assert.deepEqual(annotations.map((a) => [a.doc_id, a.ts]), [["99", 1], ["5", 3]]);
  assert.ok(annotations.every((a) => !("user" in a)));
  assert.equal((await saveItems(post(good), env, fakeGithub({}, { conflicts: 3 }))).status, 409);
});

test("sem senha certa, sem git ou com dado inválido não grava", async () => {
  const gh = fakeGithub();
  for (const p of ["errada", null, 1]) assert.equal((await saveItems(post(good, p), env, gh)).status, 401);
  assert.equal((await saveItems(post(good), {}, gh)).status, 503);
  assert.equal((await saveItems(post(good), env, null)).status, 503);
  for (const user of [undefined, "", "a", "@fulano", "x".repeat(41), "<b>oi</b>"]) assert.equal((await saveItems(post({ ...good, user }), env, gh)).status, 400);
  const field = { label: "ncm", text: "1" };
  for (const bad of [
    { id: "../1" }, { id: 5 }, { width: 0 }, { height: 1.5 }, { rows: "x" }, { rows: ["x"] }, { rows: Array(201).fill([field]) },
    { rows: [[{ label: "<b>", text: "1" }]] }, { rows: [[field, field]] }, { rows: [[{ label: "Lote ", text: "1" }]] }, { rows: [[{ label: "a_b", text: "1" }]] },
    { rows: [[{ label: "x".repeat(41), text: "1" }]] }, { rows: [Array.from({ length: 21 }, (_, i) => ({ label: `C ${i}`, text: "1" }))] }, { rows: [[{ label: "ncm", text: 1 }]] },
    { rows: [[{ label: "ncm", text: "x".repeat(301) }]] }, { rows: [[{ ...field, bbox: [5, 5, 5, 9] }]] },
    { rows: [[{ ...field, bbox: [0, 0, 1001, 9] }]] }, { rows: [[{ ...field, bbox: [0, 0, 9] }]] },
  ]) assert.equal((await saveItems(post({ ...good, ...bad }), env, gh)).status, 400, JSON.stringify(bad).slice(0, 80));
  assert.equal(gh.state.head, "c0");
});

test("linha estragada não derruba a leitura; sem git a lista vem vazia", async () => {
  assert.deepEqual(latest('{"doc_id":"1","ts":1}\nlixo\n').map((r) => r.doc_id), ["1"]);
  assert.deepEqual(await (await listItems(env, null)).json(), { annotations: [] });
  assert.ok(parseAnnotation(undefined).error);
});

test("entrar confere a senha e o nome sem gravar nada", async () => {
  const gh = fakeGithub();
  const response = await saveItems(post({ login: true, user: " Zé da Silva " }), env, gh);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { user: "Zé da Silva" });
  assert.equal((await saveItems(post({ login: true, user: "Zé" }, "errada"), env, gh)).status, 401);
  assert.equal(gh.state.head, "c0");
});

test("aceita os campos de imposto e colunas criadas por quem anota", async () => {
  const gh = fakeGithub();
  const row = [["bc_icms", "100,00"], ["aliq_icms", "18"], ["vipi", "0,00"], ["aliq_ipi", "0"], ["Número do lote (%)", "A-1"]].map(([label, text]) => ({ label, text }));
  assert.equal((await saveItems(post({ ...good, rows: [row] }), env, gh)).status, 201);
  assert.deepEqual(JSON.parse(file(gh)).item_rows[0].fields, row);
});

test("itens e demais infos são partes separadas: gravar uma não apaga a outra", async () => {
  const gh = fakeGithub();
  const { rows, ...base } = good;
  const doc = [{ label: "emit_xNome", text: "POSTO", bbox: [1, 1, 50, 9] }, { label: "dup_numero_venc_valor_2", text: "001" }, { label: "dest_IE", text: "" }];
  assert.equal((await saveItems(post(good), env, gh, () => 1)).status, 201);
  assert.equal((await saveItems(post({ ...base, doc }), env, gh, () => 2)).status, 201);
  assert.match(gh.commits[gh.state.head].message, /nota 5, demais infos \(2\)$/);
  assert.ok(!("item_rows" in JSON.parse(file(gh).trim().split("\n")[1])));
  const [saved] = (await (await listItems(env, gh)).json()).annotations;
  assert.equal(saved.item_rows.length, 1);
  assert.deepEqual(saved.doc_fields, [{ label: "emit_xNome", text: "POSTO", bbox_2d: [1, 1, 50, 9] }, { label: "dup_numero_venc_valor_2", text: "001" }]);
  assert.equal((await saveItems(post({ ...good, doc }), env, gh, () => 3)).status, 201);
  const before = gh.state.head;
  for (const bad of [undefined, "x", [{ label: "a:b", text: "1" }], [{ label: "__proto__", text: "1" }], [doc[0], doc[0]], Array.from({ length: 151 }, (_, i) => ({ label: `c${i}`, text: "1" }))]) {
    assert.equal((await saveItems(post({ ...base, doc: bad }), env, gh)).status, 400);
  }
  assert.equal(gh.state.head, before);
});
