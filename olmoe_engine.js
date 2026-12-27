/* Pure-JS OLMoE inference engine for the int8 browser export.
 *
 * Runs the exact OLMoE forward pass one token at a time with a KV cache:
 *   RMSNorm -> QK-Norm -> RoPE -> causal attention -> dropless top-k MoE (SwiGLU).
 * Weights: per-row symmetric int8 matrices + fp32 row scales; routers and norms fp32.
 */
(function (global) {
  "use strict";

  function silu(x) {
    return x / (1 + Math.exp(-x));
  }

  class OlmoeModel {
    constructor(manifest, buffer) {
      this.manifest = manifest;
      this.arch = manifest.arch;
      this.buffer = buffer;
      const A = this.arch;
      this.D = A.dim;
      this.NH = A.n_heads;
      this.HD = A.dim / A.n_heads;
      this.HALF = this.HD / 2;
      this.E = A.n_experts;
      this.K = A.top_k;
      this.L = A.n_layers;
      this.H = A.expert_hidden;
      this.V = A.vocab;
      this.eps = A.rms_eps;
      this.maxSeq = A.max_seq;
      this.len = 0;

      const t = manifest.tensors;
      // RoPE cos/sin tables (mirrors rope() in olmoe_v2.py, all positions up front).
      this.cos = new Float32Array(this.maxSeq * this.HALF);
      this.sin = new Float32Array(this.maxSeq * this.HALF);
      for (let j = 0; j < this.HALF; j++) {
        const f = 1.0 / Math.pow(A.rope_theta, j / this.HALF);
        for (let p = 0; p < this.maxSeq; p++) {
          this.cos[p * this.HALF + j] = Math.cos(p * f);
          this.sin[p * this.HALF + j] = Math.sin(p * f);
        }
      }

      const f32 = (off, n) => new Float32Array(buffer, off, n);
      const qmat = (d) => ({
        q: new Int8Array(buffer, d.offset, d.rows * d.cols),
        s: new Float32Array(buffer, d.scaleOffset, d.rows),
        rows: d.rows, cols: d.cols,
      });
      const qmat3 = (d) => ({
        q: new Int8Array(buffer, d.offset, d.experts * d.rows * d.cols),
        s: new Float32Array(buffer, d.scaleOffset, d.experts * d.rows),
        experts: d.experts, rows: d.rows, cols: d.cols,
      });
      this.tok = qmat(t.tok);
      this.norm = f32(t.norm.offset, this.D);
      this.head = qmat(t.head);
      this.layers = t.layers.map((lt) => ({
        n1: f32(lt.n1.offset, this.D),
        n2: f32(lt.n2.offset, this.D),
        qn: f32(lt.qn.offset, this.D),
        kn: f32(lt.kn.offset, this.D),
        wq: qmat(lt.wq),
        wk: qmat(lt.wk),
        wv: qmat(lt.wv),
        wo: qmat(lt.wo),
        router: f32(lt.router.offset, this.E * this.D),
        w1: qmat3(lt.w1),  // [E, 2H, D]: gate rows 0..H-1, up rows H..2H-1
        w2: qmat3(lt.w2),  // [E, D, H]
      }));

      // Per-layer KV cache: [maxSeq, D].
      this.kCache = [];
      this.vCache = [];
      for (let l = 0; l < this.L; l++) {
        this.kCache.push(new Float32Array(this.maxSeq * this.D));
        this.vCache.push(new Float32Array(this.maxSeq * this.D));
      }

      // Scratch buffers.
      this.x = new Float32Array(this.D);
      this.h = new Float32Array(this.D);
      this.q = new Float32Array(this.D);
      this.k = new Float32Array(this.D);
      this.v = new Float32Array(this.D);
      this.ctx = new Float32Array(this.D);
      this.attnOut = new Float32Array(this.D);
      this.moeOut = new Float32Array(this.D);
      this.gu = new Float32Array(2 * this.H);
      this.mid = new Float32Array(this.H);
      this.logits = new Float32Array(this.V);
      this.routerLogits = new Float32Array(this.E);
      this.routerProbs = new Float32Array(this.E);
      this.scores = new Float32Array(this.maxSeq);
      this.lastRouting = null;

      // Decoded byte cache for the tokenizer table.
      this._byteCache = new Map();
      this._decoder = new TextDecoder("utf-8", { fatal: false });
    }

    reset() { this.len = 0; }

    _rmsnorm(dst, src, w) {
      const D = this.D;
      let ss = 0;
      for (let i = 0; i < D; i++) ss += src[i] * src[i];
      const inv = 1.0 / Math.sqrt(ss / D + this.eps);
      for (let i = 0; i < D; i++) dst[i] = src[i] * inv * w[i];
    }

    // dst[r] = scales[sOff + baseOut + r] * sum_c q[(qOff + (baseOut + r) * cols) + c] * x[c]
    _matvec(dst, q, scales, rows, cols, x, qOff, sOff, baseOut) {
      qOff = qOff || 0; sOff = sOff || 0; baseOut = baseOut || 0;
      for (let r = 0; r < rows; r++) {
        const row = qOff + (baseOut + r) * cols;
        let acc = 0;
        for (let c = 0; c < cols; c++) acc += q[row + c] * x[c];
        dst[r] = acc * scales[sOff + baseOut + r];
      }
    }

    _rope(vec, pos) {
      const NH = this.NH, HD = this.HD, HALF = this.HALF;
      const base = pos * HALF;
      for (let h = 0; h < NH; h++) {
        const b = h * HD;
        for (let j = 0; j < HALF; j++) {
          const x1 = vec[b + j];
          const x2 = vec[b + HALF + j];
          const c = this.cos[base + j], s = this.sin[base + j];
          vec[b + j] = x1 * c - x2 * s;
          vec[b + HALF + j] = x1 * s + x2 * c;
        }
      }
    }

    /* Process one token at the next position. Returns this.logits (reused buffer!). */
    forward(tokenId, recordRouting) {
      const A = this.arch, D = this.D, NH = this.NH, HD = this.HD, E = this.E, K = this.K, H = this.H;
      const pos = this.len;
      if (pos >= this.maxSeq) throw new Error("context length exceeded");
      const x = this.x, h = this.h, q = this.q, k = this.k, v = this.v, ctx = this.ctx;
      // Token embedding lookup.
      const tok = this.tok;
      const tOff = tokenId * D;
      const ts = tok.s[tokenId];
      for (let i = 0; i < D; i++) x[i] = tok.q[tOff + i] * ts;

      const routing = recordRouting ? [] : null;
      const scale = 1.0 / Math.sqrt(HD);

      for (let l = 0; l < this.L; l++) {
        const ly = this.layers[l];
        // ---- attention ----
        this._rmsnorm(h, x, ly.n1);
        this._matvec(q, ly.wq.q, ly.wq.s, D, D, h);
        this._matvec(k, ly.wk.q, ly.wk.s, D, D, h);
        this._matvec(v, ly.wv.q, ly.wv.s, D, D, h);
        // QK-Norm over the full projection (same as OLMoE reference / HF OLMoE).
        this._rmsnorm(q, q, ly.qn);
        this._rmsnorm(k, k, ly.kn);
        this._rope(q, pos);
        this._rope(k, pos);
        const kc = this.kCache[l], vc = this.vCache[l];
        const off = pos * D;
        for (let i = 0; i < D; i++) { kc[off + i] = k[i]; vc[off + i] = v[i]; }
        for (let hh = 0; hh < NH; hh++) {
          const hb = hh * HD;
          let maxS = -Infinity;
          for (let t = 0; t <= pos; t++) {
            const kb = t * D + hb;
            let s = 0;
            for (let d = 0; d < HD; d++) s += q[hb + d] * kc[kb + d];
            s *= scale;
            this.scores[t] = s;
            if (s > maxS) maxS = s;
          }
          let z = 0;
          for (let t = 0; t <= pos; t++) { const e = Math.exp(this.scores[t] - maxS); this.scores[t] = e; z += e; }
          for (let d = 0; d < HD; d++) {
            let acc = 0;
            for (let t = 0; t <= pos; t++) acc += (this.scores[t] / z) * vc[t * D + hb + d];
            ctx[hb + d] = acc;
          }
        }
        this._matvec(this.attnOut, ly.wo.q, ly.wo.s, D, D, ctx);
        for (let i = 0; i < D; i++) x[i] += this.attnOut[i];

        // ---- sparse MoE: top-k of 64 experts, no shared experts, dropless ----
        this._rmsnorm(h, x, ly.n2);
        const rw = ly.router;
        let maxLogit = -Infinity;
        for (let e = 0; e < E; e++) {
          let acc = 0;
          const ro = e * D;
          for (let d = 0; d < D; d++) acc += rw[ro + d] * h[d];
          this.routerLogits[e] = acc;
          if (acc > maxLogit) maxLogit = acc;
        }
        let sumP = 0;
        for (let e = 0; e < E; e++) { const p = Math.exp(this.routerLogits[e] - maxLogit); this.routerProbs[e] = p; sumP += p; }
        for (let e = 0; e < E; e++) this.routerProbs[e] /= sumP;
        const order = [];
        for (let e = 0; e < E; e++) order.push(e);
        order.sort((a, b) => (this.routerProbs[b] - this.routerProbs[a]) || (a - b));
        const topE = order.slice(0, K);
        const topP = topE.map((e) => this.routerProbs[e]);

        this.moeOut.fill(0);
        const w1 = ly.w1, w2 = ly.w2;
        for (let j = 0; j < K; j++) {
          const e = topE[j];
          const wgt = topP[j];
          const w1Base = e * (2 * H) * D;
          const w1sBase = e * (2 * H);
          for (let r = 0; r < 2 * H; r++) {
            const row = w1Base + r * D;
            let acc = 0;
            for (let c = 0; c < D; c++) acc += w1.q[row + c] * h[c];
            this.gu[r] = acc * w1.s[w1sBase + r];
          }
          for (let r = 0; r < H; r++) this.mid[r] = silu(this.gu[r]) * this.gu[H + r];
          const w2Base = e * D * H;
          const w2sBase = e * D;
          for (let r = 0; r < D; r++) {
            const row = w2Base + r * H;
            let acc = 0;
            for (let c = 0; c < H; c++) acc += w2.q[row + c] * this.mid[c];
            this.moeOut[r] += wgt * acc * w2.s[w2sBase + r];
          }
        }
        for (let i = 0; i < D; i++) x[i] += this.moeOut[i];
        if (routing) routing.push({ experts: topE, probs: topP });
      }
      this.len += 1;
      this.lastRouting = routing;

      this._rmsnorm(h, x, this.norm);
      this._matvec(this.logits, this.head.q, this.head.s, this.V, D, h);
      return this.logits;
    }

    /* Decode a token id list to text via the manifest's byte table (GPT-2 byte alphabet). */
    bytesFor(ids) {
      const chunks = [];
      let total = 0;
      const table = this.manifest.vocab_b64;
      for (const id of ids) {
        let u = this._byteCache.get(id);
        if (!u) {
          const bin = atob(table[id]);
          u = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
          this._byteCache.set(id, u);
        }
        chunks.push(u); total += u.length;
      }
      const all = new Uint8Array(total);
      let p = 0;
      for (const c of chunks) { all.set(c, p); p += c.length; }
      return all;
    }

    decode(ids) {
      return this._decoder.decode(this.bytesFor(ids));
    }

    static decodeBytes(manifest, ids) {
      const chunks = [];
      let total = 0;
      const table = manifest.vocab_b64;
      for (const id of ids) {
        const bin = atob(table[id]);
        const u = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
        chunks.push(u); total += u.length;
      }
      const all = new Uint8Array(total);
      let p = 0;
      for (const c of chunks) { all.set(c, p); p += c.length; }
      return new TextDecoder("utf-8", { fatal: false }).decode(all);
    }
  }

  global.OlmoeModel = OlmoeModel;
  if (typeof module !== "undefined" && module.exports) module.exports = { OlmoeModel };
})(typeof globalThis !== "undefined" ? globalThis : this);
