/* One worker per job, so listening, reading and speaking never hold each other up. */
importScripts("ort.wasm.min.js", "speech.js");
ort.env.wasm.numThreads = 1;                 // more would need headers that GitHub Pages doesn't send
ort.env.wasm.wasmPaths = new URL("./", self.location.href).href;
ort.env.logLevel = "error";

let job, work;
async function phonemes(text, voice) {       // turns spelling into sounds, using espeak-ng
  if (!self.createPiperPhonemize) importScripts("piper_phonemize.js");
  const lines = [];
  const espeak = await createPiperPhonemize({
    print: l => lines.push(l), printErr() {}, locateFile: f => new URL(f, self.location.href).href, getPreloadedPackage: () => job.sounds.slice(0),
  });
  try { espeak.callMain(["-l", voice, "--input", JSON.stringify([{text}]), "--espeak_data", "/espeak-ng-data"]); } catch (e) { if (!lines.length) throw e; }
  return JSON.parse(lines[0]).phoneme_ids;
}
const jobs = {
  async ears({mel, embed, wake, speech}) {
    const w = await Hearing.WakeWord.load(ort, mel, embed, wake), s = await Hearing.Speech.load(ort, speech);
    let line = Promise.resolve(), waiting = 0;
    return {
      hear(frame) {
        if (waiting > 25) return;             // two seconds behind: skip rather than fall further back
        waiting++;
        line = line.then(async () => { const [sure, talking] = [await w.hear(frame), await s.hear(frame)]; waiting--; postMessage({kind: "heard", sure, talking, frame}, [frame.buffer]); });
      },
      reset() { line = line.then(() => w.reset()); },
    };
  },
  async words({model, tokens}) {
    const m = await Hearing.Words.load(ort, model, tokens);
    await m.read(new Float32Array(16000));    // the first run is slow, so get it out of the way
    return {read: ({pcm}) => m.read(pcm)};
  },
  async voice({voices, first}) {
    const all = {};                           // each voice opens when it's first wanted
    const open = name => all[name] ||= Hearing.Voice.load(ort, voices[name].model, voices[name].config, phonemes);
    await open(first);
    return {
      async say({text, voice, pace}) { return (await open(voice)).say(text, pace); },
      async add({which, model, config}) { voices[which] = {model, config}; await open(which); },
    };
  },
};
self.onmessage = async ({data}) => {
  if (data.kind === "start") {
    try { job = data.files; work = await jobs[data.job](data.files); postMessage({kind: "ready"}); }
    catch (e) { postMessage({kind: "failed", why: String(e?.message || e)}); }
  } else if (data.kind === "ask") {
    try { const answer = await work[data.name](data); postMessage({kind: "answer", id: data.id, answer}, answer?.pcm ? [answer.pcm.buffer] : []); }
    catch (e) { postMessage({kind: "answer", id: data.id, error: String(e?.message || e)}); }
  } else if (data.kind === "frame") work.hear(data.frame);
  else if (data.kind === "reset") work.reset();
};
