/* Hearing and speaking, all on the headset.
   Used inside web workers (see worker.js), so the lights never stutter while he thinks.

   - WakeWord: a port of openWakeWord's streaming detector, with its "hey jarvis" model
   - Speech:   Silero's voice detector, to know when you start and stop talking
   - Words:    NVIDIA NeMo's speech recognition, with a CTC decoder
   - Voice:    a Piper voice */
const Hearing = (() => {
  const RATE = 16000, FRAME = 1280;                       // 80 ms, the step the wake word expects
  const options = {executionProviders: ["wasm"], graphOptimizationLevel: "all"};
  const open = (ort, bytes) => ort.InferenceSession.create(bytes, options);
  const floats = (ort, data, shape) => new ort.Tensor("float32", data, shape);

  class WakeWord {
    static async load(ort, mel, embed, wake) {
      const w = new WakeWord();
      w.ort = ort;
      [w.mel, w.embed, w.wake] = [await open(ort, mel), await open(ort, embed), await open(ort, wake)];
      await w.reset();
      return w;
    }
    async reset() {
      this.raw = new Float32Array(FRAME + 480);
      this.mels = new Float32Array(76 * 32).fill(1);
      this.seen = 0;
      if (!this.blank) {                                    // what a few seconds of faint noise looks like
        this.features = new Float32Array(16 * 96);
        for (let i = 0; i < 26; i++) await this._features(Float32Array.from({length: FRAME}, () => Math.random() * 2000 - 1000));
        this.blank = this.features.slice(); this.mels.fill(1); this.raw.fill(0);
      }
      this.features = this.blank.slice();
    }
    async _features(frame) {
      this.raw.copyWithin(0, FRAME); this.raw.set(frame, 480);
      const spec = Object.values(await this.mel.run({[this.mel.inputNames[0]]: floats(this.ort, this.raw.slice(), [1, this.raw.length])}))[0].data;
      this.mels.copyWithin(0, spec.length);
      const at = this.mels.length - spec.length;
      for (let i = 0; i < spec.length; i++) this.mels[at + i] = spec[i] / 10 + 2;
      const e = Object.values(await this.embed.run({[this.embed.inputNames[0]]: floats(this.ort, this.mels.slice(), [1, 76, 32, 1])}))[0].data;
      this.features.copyWithin(0, 96); this.features.set(e, 15 * 96);
    }
    /* frame: 1280 samples on the 16-bit scale. Returns how sure it is, 0 to 1. */
    async hear(frame) {
      await this._features(frame);
      const out = Object.values(await this.wake.run({[this.wake.inputNames[0]]: floats(this.ort, this.features.slice(), [1, 16, 96])}))[0].data[0];
      return ++this.seen <= 5 ? 0 : out;
    }
  }

  class Speech {
    static async load(ort, model) { const s = new Speech(); s.ort = ort; s.model = await open(ort, model); s.reset(); return s; }
    reset() { this.h = new Float32Array(128); this.c = new Float32Array(128); }
    async hear(frame) {                                      // chance that someone is talking
      let sum = 0;
      for (let i = 0; i < FRAME; i += 640) {
        const out = await this.model.run({
          input: floats(this.ort, frame.slice(i, i + 640).map(v => v / 32767), [1, 640]),
          h: floats(this.ort, this.h, [2, 1, 64]), c: floats(this.ort, this.c, [2, 1, 64]),
          sr: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(RATE)]), []),
        });
        const [p, h, c] = this.model.outputNames.map(n => out[n].data);
        sum += p[0]; this.h = h; this.c = c;
      }
      return sum / 2;
    }
  }

  /* the pictures of sound that NeMo's models read */
  const N = 512, HOP = 160, WIN = 400, BANDS = 80;
  const hann = Float64Array.from({length: WIN}, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (WIN - 1)));
  const bank = (() => {
    const mel = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27);
    const hz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * (Math.log(6.4) / 27));
    const edge = Array.from({length: BANDS + 2}, (_, i) => hz(mel(RATE / 2) * i / (BANDS + 1)));
    return Array.from({length: BANDS}, (_, b) => {
      const [lo, mid, hi] = edge.slice(b, b + 3), row = [];
      for (let k = 0; k <= N / 2; k++) {
        const f = k * RATE / N, w = Math.max(0, Math.min((f - lo) / (mid - lo), (hi - f) / (hi - mid))) * 2 / (hi - lo);
        if (w > 0) row.push([k, w]);
      }
      return row;
    });
  })();
  const flip = Uint16Array.from({length: N}, (_, i) => { let r = 0; for (let b = 0; b < 9; b++) r |= (i >> b & 1) << (8 - b); return r; });
  const cos = Float64Array.from({length: N / 2}, (_, i) => Math.cos(2 * Math.PI * i / N)), sin = Float64Array.from({length: N / 2}, (_, i) => -Math.sin(2 * Math.PI * i / N));
  function fft(re, im) {
    for (let i = 0; i < N; i++) if (flip[i] > i) { [re[i], re[flip[i]]] = [re[flip[i]], re[i]]; }
    im.fill(0);
    for (let len = 2; len <= N; len *= 2) for (let i = 0; i < N; i += len) for (let j = 0, k = 0; j < len / 2; j++, k += N / len) {
      const a = i + j, b = a + len / 2, x = re[b] * cos[k] - im[b] * sin[k], y = re[b] * sin[k] + im[b] * cos[k];
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
  function spectrogram(audio) {                              // audio: -1 to 1
    const x = new Float64Array(audio.length + N);
    for (let i = 0; i < audio.length; i++) x[i + N / 2] = audio[i] - (i ? .97 * audio[i - 1] : 0);
    const T = Math.floor(audio.length / HOP) + 1, out = new Float32Array(BANDS * T), re = new Float64Array(N), im = new Float64Array(N);
    for (let t = 0; t < T; t++) {
      re.fill(0);
      for (let i = 0; i < WIN; i++) re[i + (N - WIN) / 2] = x[t * HOP + i + (N - WIN) / 2] * hann[i];
      fft(re, im);
      for (let b = 0; b < BANDS; b++) { let e = 0; for (const [k, w] of bank[b]) e += w * (re[k] ** 2 + im[k] ** 2); out[b * T + t] = Math.log(e + 2 ** -24); }
    }
    const real = Math.max(2, Math.floor(audio.length / HOP));
    for (let b = 0; b < BANDS; b++) {
      const row = out.subarray(b * T, b * T + T); let mean = 0, sq = 0;
      for (let t = 0; t < real; t++) mean += row[t]; mean /= real;
      for (let t = 0; t < real; t++) sq += (row[t] - mean) ** 2;
      const sd = Math.sqrt(sq / (real - 1)) + 1e-5;
      for (let t = 0; t < T; t++) row[t] = t < real ? (row[t] - mean) / sd : 0;
    }
    return {data: out, frames: T, real};
  }

  class Words {
    static async load(ort, model, tokens) {
      const w = new Words(); w.ort = ort; w.model = await open(ort, model);
      w.tokens = tokens.trimEnd().split("\n").map(l => l.replace(/\s+\d+$/, ""));
      return w;
    }
    async read(pcm) {                                        // pcm on the 16-bit scale
      const s = spectrogram(pcm.map(v => v / 32768));
      const out = Object.values(await this.model.run({
        audio_signal: floats(this.ort, s.data, [1, BANDS, s.frames]), length: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(s.real)]), [1]),
      }))[0], [, T, V] = out.dims, p = out.data;
      let text = "", last = -1;
      for (let t = 0; t < T; t++) {
        let best = 0; for (let v = 1; v < V; v++) if (p[t * V + v] > p[t * V + best]) best = v;
        if (best !== last && best !== V - 1) text += this.tokens[best];
        last = best;
      }
      return text.replace(/\u2581/g, " ").replace(/\s+/g, " ").trim();
    }
  }

  class Voice {
    static async load(ort, model, config, phonemizer) {
      const v = new Voice(); v.ort = ort; v.model = await open(ort, model); v.config = config; v.phonemizer = phonemizer;
      return v;
    }
    async say(text, pace = 1) {
      const {inference: i, audio} = this.config, ids = await this.phonemizer(text, this.config.espeak.voice);
      const out = await this.model.run({
        input: new this.ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
        input_lengths: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(ids.length)]), [1]),
        scales: floats(this.ort, Float32Array.from([i.noise_scale, i.length_scale / pace, i.noise_w]), [3]),
      });
      const pcm = Object.values(out)[0].data; let top = .01;
      for (const x of pcm) top = Math.max(top, Math.abs(x));
      return {pcm: pcm.map(x => x / top * .9), rate: audio.sample_rate};
    }
  }
  return {RATE, FRAME, WakeWord, Speech, Words, Voice, spectrogram};
})();
if (typeof module !== "undefined") module.exports = Hearing;
