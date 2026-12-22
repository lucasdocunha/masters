// Repassa PDFs da Câmara para o pdf.js desenhar miniaturas: o site da Câmara não envia CORS.
// Só aceita URLs de comprovantes da cota parlamentar e não segue redirecionamentos.
import { PDF_URL } from "./labels.js";

const TIMEOUT = 8000;
const HEDGE = 1000;
export const MAX_BYTES = 4_400_000; // limite de resposta das funções do Vercel (4,5 MB)

const fail = (status, error) => new Response(JSON.stringify({ error }), {
  status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
});

// A conexão com a Câmara às vezes trava: sem resposta em 1 s (ou se falhar), abre outra em paralelo, até três; vale a
// primeira que chegar.
function hedge(attempt, tries = 3) {
  return new Promise((resolve, reject) => {
    let started = 0, failed = 0, timer;
    const next = () => {
      clearTimeout(timer);
      if (started === tries) return;
      started++;
      timer = setTimeout(next, HEDGE);
      attempt().then((v) => { clearTimeout(timer); started = tries; resolve(v); }, (err) => {
        if (++failed === tries) reject(err);
        else next();
      });
    };
    next();
  });
}

export async function proxyPdf(request, fetchImpl = fetch) {
  const target = new URL(request.url).searchParams.get("url") ?? "";
  if (!PDF_URL.test(target)) return fail(400, "URL de PDF inválida.");
  const attempt = async () => {
    const response = await fetchImpl(target, { redirect: "manual", headers: { "User-Agent": "ceap-rotulagem" }, signal: AbortSignal.timeout(TIMEOUT) });
    const small = Number(response.headers.get("content-length") ?? 0) <= MAX_BYTES;
    return [response, response.status === 200 && small ? new Uint8Array(await response.arrayBuffer()) : null];
  };
  let upstream, bytes;
  try { [upstream, bytes] = await hedge(attempt); } catch { return fail(502, "A Câmara não respondeu."); }
  if (upstream.status !== 200) return fail(upstream.status === 404 ? 404 : 502, `A Câmara respondeu ${upstream.status}.`);
  if (!bytes) return fail(413, "PDF grande demais para a miniatura.");
  if (bytes.length > MAX_BYTES) return fail(413, "PDF grande demais para a miniatura.");
  if (String.fromCharCode(...bytes.subarray(0, 5)) !== "%PDF-") return fail(502, "A resposta não é um PDF.");
  return new Response(bytes, {
    status: 200,
    headers: { "Content-Type": "application/pdf", "Cache-Control": "public, max-age=86400, s-maxage=604800, immutable" },
  });
}

export const GET = (request) => proxyPdf(request);
