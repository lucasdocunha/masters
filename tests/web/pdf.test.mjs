// Rodar com: node --test tests/web/
import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_BYTES, proxyPdf } from "../../web/api/pdf.js";

const ok = "https://www.camara.leg.br/cota-parlamentar/documentos/publ/1001/2014/5457507.pdf";
const get = (url) => new Request(`http://x/api/pdf?url=${encodeURIComponent(url)}`);
const pdf = (body = "%PDF-1.4 x", init = {}) => async () => new Response(body, { status: 200, ...init });

test("repassa o PDF da Câmara com cache", async () => {
  const response = await proxyPdf(get(ok), pdf());
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-type"), "application/pdf");
  assert.equal(await response.text(), "%PDF-1.4 x");
});

test("recusa qualquer outro endereço sem buscar", async () => {
  let fetched = false;
  const spy = async () => { fetched = true; return new Response("%PDF-"); };
  for (const url of [
    "https://evil.example/cota-parlamentar/documentos/publ/1/2014/1.pdf", "http://www.camara.leg.br/cota-parlamentar/documentos/publ/1/2014/1.pdf",
    `${ok}?x=1`, "https://www.camara.leg.br/cota-parlamentar/documentos/publ/../../x.pdf", "",
  ]) assert.equal((await proxyPdf(get(url), spy)).status, 400, url);
  assert.equal(fetched, false);
});

test("redirecionamento, erro, não-PDF e arquivo grande não passam", async () => {
  assert.equal((await proxyPdf(get(ok), async () => new Response(null, { status: 302, headers: { location: "https://x" } }))).status, 502);
  assert.equal((await proxyPdf(get(ok), async () => new Response("", { status: 404 }))).status, 404);
  assert.equal((await proxyPdf(get(ok), pdf("<html>"))).status, 502);
  assert.equal((await proxyPdf(get(ok), pdf("%PDF-", { headers: { "content-length": String(MAX_BYTES + 1) } }))).status, 413);
  assert.equal((await proxyPdf(get(ok), pdf(`%PDF-${"x".repeat(MAX_BYTES)}`))).status, 413);
  assert.equal((await proxyPdf(get(ok), async () => { throw new Error("rede"); })).status, 502);
});

test("conexão travada com a Câmara é tentada de novo, no máximo três vezes", async () => {
  const url = "https://www.camara.leg.br/cota-parlamentar/documentos/publ/1/2020/5.pdf";
  const run = async (failures) => {
    let calls = 0;
    const response = await proxyPdf(new Request(`http://x/api/pdf?url=${encodeURIComponent(url)}`), async () => {
      if (++calls <= failures) throw new Error("timeout");
      return new Response("%PDF-1.4");
    });
    return [response.status, calls];
  };
  assert.deepEqual(await run(2), [200, 3]);
  assert.deepEqual(await run(9), [502, 3]);
});

test("resposta lenta da Câmara não segura a nota: a segunda conexão ganha", async () => {
  let calls = 0;
  const t0 = Date.now();
  const response = await proxyPdf(get(ok), () => (++calls === 1 ? new Promise((r) => setTimeout(() => r(new Response("%PDF-lenta")), 3000)) : Promise.resolve(new Response("%PDF-1.4"))));
  assert.equal(await response.text(), "%PDF-1.4");
  assert.equal(calls, 2);
  assert.ok(Date.now() - t0 < 2000);
});
