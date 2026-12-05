// AI 목소리 (Supertone "Supertonic 2", OpenRAIL) — 글을 이 컴퓨터 안에서 목소리로 바꾼다.
// tts.html 과 editor.html 이 함께 쓴다.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const HF = 'https://huggingface.co/Supertone/supertonic-2/resolve/main/';
const CACHE = 'supertonic-2';
const MAXLEN = 120;              // 한국어는 한 번에 120자 이하로 나눠 만든다
const SIZES = { 'onnx/duration_predictor.onnx': 1.6e6, 'onnx/text_encoder.onnx': 27e6, 'onnx/vector_estimator.onnx': 132e6, 'onnx/vocoder.onnx': 101e6 };

export const VOICES = [['F1', '여자 1'], ['F2', '여자 2'], ['F3', '여자 3'], ['F4', '여자 4'], ['F5', '여자 5'], ['M1', '남자 1'], ['M2', '남자 2'], ['M3', '남자 3'], ['M4', '남자 4'], ['M5', '남자 5']];

// 글을 문장 단위로 나누고, 긴 문장은 쉼표·띄어쓰기에서 자른다
export function chunks(s) {
  const out = [];
  for (const para of s.replace(/\r/g, '').split(/\n+/)) {
    const sents = para.trim().split(/(?<=[.!?。…~])\s+/).filter(Boolean);
    let cur = '';
    for (let sen of sents) {
      while (sen.length > MAXLEN) {
        let cut = Math.max(sen.lastIndexOf(',', MAXLEN), sen.lastIndexOf(' ', MAXLEN));
        if (cut < MAXLEN / 3) cut = MAXLEN;
        const head = sen.slice(0, cut + 1).trim(); sen = sen.slice(cut + 1).trim();
        if (cur) { out.push(cur); cur = ''; }
        out.push(head);
      }
      if (cur && (cur + ' ' + sen).length > MAXLEN) { out.push(cur); cur = sen; }
      else cur = cur ? cur + ' ' + sen : sen;
    }
    if (cur) out.push(cur);
  }
  return out.filter(c => c.replace(/[\s.,!?~…'"]/g, '').length);
}

let ort = null, tts = null, loading = null;
export const isReady = () => !!tts;

// 모델 파일은 브라우저 저장소(Cache)에 넣어 두고 다음부터는 거기서 꺼낸다
async function getFile(name, onBytes) {
  const url = HF + name;
  let cache = null; try { cache = await caches.open(CACHE); } catch (e) {}
  const hit = cache && await cache.match(url);
  if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength, true); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${name} 받기 실패 (${res.status})`);
  const reader = res.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onBytes(got, false); }
  const buf = new Uint8Array(got); let p = 0; for (const x of parts) { buf.set(x, p); p += x.length; }
  try { await cache?.put(url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {}
  return buf.buffer;
}

// onStatus(글, 진행 0~1 또는 -1(모름))
export async function load(onStatus = () => {}) {
  if (tts) return tts;
  if (loading) return loading;
  loading = (async () => {
    onStatus('AI 목소리 준비하는 중…', 0);
    ort = await import(ORT + 'ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    ort.env.logLevel = 'error';
    const got = {}, total = Object.values(SIZES).reduce((a, b) => a + b, 0);
    const track = name => (n, cached) => {
      got[name] = n; const sum = Object.values(got).reduce((a, b) => a + b, 0);
      onStatus(cached ? 'AI 목소리 불러오는 중…' : `AI 목소리 모델 내려받는 중… ${Math.round(sum / 1e6)} / ${Math.round(total / 1e6)}MB (처음 한 번만)`, Math.min(1, sum / total));
    };
    const [cfg, indexer] = await Promise.all([fetch(HF + 'onnx/tts.json').then(r => r.json()), fetch(HF + 'onnx/unicode_indexer.json').then(r => r.json())]);
    const bufs = {};
    for (const n of Object.keys(SIZES)) bufs[n] = await getFile(n, track(n));
    onStatus('AI 목소리 켜는 중…', -1);
    const mk = async eps => {
      const o = { executionProviders: eps, graphOptimizationLevel: 'all', logSeverityLevel: 3 };
      const s = {};
      for (const [k, n] of [['dp', 'onnx/duration_predictor.onnx'], ['enc', 'onnx/text_encoder.onnx'], ['vec', 'onnx/vector_estimator.onnx'], ['voc', 'onnx/vocoder.onnx']]) s[k] = await ort.InferenceSession.create(new Uint8Array(bufs[n]), o);
      return s;
    };
    let s = null, dev = 'wasm';
    if (navigator.gpu) { try { s = await mk(['webgpu']); dev = 'webgpu'; } catch (e) { console.warn('WebGPU 안 됨, WASM으로', e); } }
    if (!s) s = await mk(['wasm']);
    const t = { cfg, indexer, s, dev, sr: cfg.ae.sample_rate, styles: {} };
    // 처음 한 번 짧게 돌려 두면(그래픽 카드 준비) 다음부터 빨라진다
    onStatus('AI 목소리 켜는 중… 처음에는 1분쯤 걸릴 수 있어요', -1);
    try { await one(t, '가.', await getStyle(t, 'F1'), 1, 1, () => {}); } catch (e) { console.warn('준비 실행 실패', e); }
    return t;
  })();
  try { tts = await loading; return tts; } finally { loading = null; }
}
export const device = () => tts?.dev;
// 모델을 이미 받아 둔 브라우저인지 (받아 두었으면 미리 켜 둬도 된다)
export async function isCached() { try { return !!(await (await caches.open(CACHE)).match(HF + 'onnx/vector_estimator.onnx')); } catch (e) { return false; } }

async function getStyle(t, v) {
  if (t.styles[v]) return t.styles[v];
  const j = await (await fetch(HF + `voice_styles/${v}.json`)).json();
  const ten = o => new ort.Tensor('float32', Float32Array.from(o.data.flat(Infinity)), o.dims);
  return t.styles[v] = { ttl: ten(j.style_ttl), dp: ten(j.style_dp) };
}
function prep(s) {
  s = s.normalize('NFKD');
  s = s.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}️]/gu, '');
  const rep = { '–': '-', '‑': '-', '—': '-', '_': ' ', '“': '"', '”': '"', '‘': "'", '’': "'", '´': "'", '`': "'", '[': ' ', ']': ' ', '|': ' ', '/': ' ', '#': ' ', '→': ' ', '←': ' ' };
  for (const [k, v] of Object.entries(rep)) s = s.replaceAll(k, v);
  s = s.replace(/[♥☆♡©\\]/g, '').replace(/ ([,.!?;:'])/g, '$1').replace(/\s+/g, ' ').trim();
  if (!/[.!?;:,'"')\]}…。」』】〉》›»]$/.test(s)) s += '.';
  return `<ko>${s}</ko>`;
}
async function one(t, str, style, steps, speed, onStep) {
  const { cfg, indexer, s } = t;
  const p = prep(str), n = [...p].length, ids = new BigInt64Array(n); let i = 0;
  for (const ch of p) { const c = ch.codePointAt(0); ids[i++] = BigInt(c < indexer.length ? indexer[c] : -1); }
  const idT = new ort.Tensor('int64', ids, [1, n]), maskT = new ort.Tensor('float32', new Float32Array(n).fill(1), [1, 1, n]);
  const dur = (await s.dp.run({ text_ids: idT, style_dp: style.dp, text_mask: maskT })).duration.data[0] / speed;
  const emb = (await s.enc.run({ text_ids: idT, style_ttl: style.ttl, text_mask: maskT })).text_emb;
  const chunk = cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor, dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor;
  const wavLen = Math.floor(dur * t.sr), L = Math.max(1, Math.ceil(wavLen / chunk));
  let xt = new Float32Array(dim * L);
  for (let k = 0; k < xt.length; k++) { const u1 = Math.max(1e-4, Math.random()), u2 = Math.random(); xt[k] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }
  const lmT = new ort.Tensor('float32', new Float32Array(L).fill(1), [1, 1, L]);
  const totT = new ort.Tensor('float32', new Float32Array([steps]), [1]);
  for (let st = 0; st < steps; st++) {
    onStep(st / steps);
    const out = await s.vec.run({ noisy_latent: new ort.Tensor('float32', xt, [1, dim, L]), text_emb: emb, style_ttl: style.ttl, latent_mask: lmT, text_mask: maskT, current_step: new ort.Tensor('float32', new Float32Array([st]), [1]), total_step: totT });
    xt = Float32Array.from(out.denoised_latent.data);
  }
  const wav = (await s.voc.run({ latent: new ort.Tensor('float32', xt, [1, dim, L]) })).wav_tts.data;
  return wav.slice(0, Math.min(wav.length, wavLen));
}

// 글 전체를 목소리로. isCancelled() 가 참이면 중간에 멈춘다. 돌려주는 값: { samples, sr } 또는 null(멈춤)
export async function speak(text, { voice = 'F1', steps = 6, speed = 1.05, onStatus = () => {}, isCancelled = () => false } = {}) {
  const parts = chunks(text);
  if (!parts.length) throw new Error('empty');
  const t = await load(onStatus);
  if (isCancelled()) return null;
  const style = await getStyle(t, voice);
  const pieces = [], gap = new Float32Array(Math.round(t.sr * .3)); let total = 0;
  for (let i = 0; i < parts.length; i++) {
    if (isCancelled()) return null;
    const w = await one(t, parts[i], style, steps, speed, f => onStatus(`목소리 만드는 중… ${i + 1} / ${parts.length} 문장`, (i + f) / parts.length));
    if (i) { pieces.push(gap); total += gap.length; }
    pieces.push(w); total += w.length;
  }
  const samples = new Float32Array(total); let p = 0; for (const x of pieces) { samples.set(x, p); p += x.length; }
  return { samples, sr: t.sr };
}

export function toWav(f32, sr) {
  const b = new ArrayBuffer(44 + f32.length * 2), v = new DataView(b), w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + f32.length * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, f32.length * 2, true);
  for (let i = 0; i < f32.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, f32[i])) * 32767, true);
  return new Blob([b], { type: 'audio/wav' });
}
