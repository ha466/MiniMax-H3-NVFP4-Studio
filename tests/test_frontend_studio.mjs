import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const source = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
function functionSource(name) {
  const rest = source.slice(source.indexOf(`function ${name}(`));
  assert.ok(rest.startsWith(`function ${name}(`), `Missing ${name}`);
  for (
    let end = rest.indexOf("\n");
    end !== -1;
    end = rest.indexOf("\n", end + 1)
  ) {
    const candidate = rest.slice(0, end);
    try {
      new vm.Script(candidate);
      return candidate;
    } catch {}
  }
  throw new Error(`Could not isolate ${name}`);
}
function load(names, globals = {}) {
  return vm.runInNewContext(
    `${names.map(functionSource).join("\n")}\n({${names.join(",")}})`,
    { URL, ...globals },
  );
}
const limits = { max_count: 4, min_strength: -2, max_strength: 2 };
const validation = load(["normalizeLoraSource", "validateLoras"], {
  loraLimits: () => limits,
});
const row = (source = "author/model", overrides = {}) => ({
  source,
  filename: "style.safetensors",
  strength: 1,
  enabled: true,
  ...overrides,
});

test("entire inline module has valid JavaScript syntax", () => {
  const result = spawnSync(
    process.execPath,
    ["--check", "--input-type=module"],
    { input: source, encoding: "utf8" },
  );
  assert.equal(result.status, 0, result.stderr);
});
test("ordinary LoRA payload retains file/revision and uses strength", () => {
  const result = validation.validateLoras([
    row("author/model", { revision: "v2", strength: -0.5 }),
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(result)), [
    {
      source: "author/model",
      filename: "style.safetensors",
      revision: "v2",
      strength: -0.5,
      enabled: true,
    },
  ]);
});
test("disabled unfinished LoRA entries are omitted", () => {
  assert.equal(
    validation.validateLoras([row("", { enabled: false })]).length,
    0,
  );
});
test("same repo may supply distinct LoRA files, but exact duplicate is rejected", () => {
  assert.equal(
    validation.validateLoras([
      row(),
      row("author/model", { filename: "other.safetensors" }),
    ]).length,
    2,
  );
  assert.throws(() => validation.validateLoras([row(), row()]), /Duplicate/);
});
test("ambiguous inspected repo requires explicit file selection", () => {
  assert.throws(
    () =>
      validation.validateLoras([
        row("author/model", {
          filename: "",
          resolved: { files: ["a.safetensors", "b.safetensors"] },
        }),
      ]),
    /Select/,
  );
});
test("rejects non-HF URLs, credentials, and invalid strengths", () => {
  for (const url of [
    "https://example.com/file.safetensors",
    "https://huggingface.co@other.com/a/b",
    "http://huggingface.co/a/b",
    "https://huggingface.co/a/b?token=secret",
  ])
    assert.throws(() => validation.normalizeLoraSource(url));
  for (const strength of ["", NaN, Infinity, -2.1, 2.1])
    assert.throws(() => validation.validateLoras([row("a/b", { strength })]));
  assert.throws(
    () =>
      validation.validateLoras(
        Array.from({ length: 5 }, (_, i) => row(`author/model${i}`)),
      ),
    /up to/,
  );
});
test("reference tokens match conditioner syntax and independent audio numbering", () => {
  const { referenceTag } = load(["referenceTag"], {
    MEDIA: {
      images: { tag: "Picture" },
      audios: { tag: "Audio" },
      videos: { tag: "Video" },
    },
  });
  assert.equal(referenceTag("images", 0), "<Picture 1>");
  assert.equal(referenceTag("audios", 1), "<Audio 2>");
  assert.equal(referenceTag("videos", 0), "<Video 1>");
});
function inputFixture({ mode = "basic", legacy = false, loras = { off: {} } } = {}) {
  const saved = {
    prompt: "Scene",
    mode,
    canvas: "960x544",
    duration: 5,
    steps: 28,
    seed: 42,
    upsample: false,
    lora: "off",
  };
  const state = {
    mode,
    cfg: { canvases: [saved.canvas], ...(legacy ? {} : { capabilities: {} }) },
    images: [],
    videos: [],
    audios: [],
    first: { file: "first.png" },
    last: { file: "last.png" },
    loras: [],
    library: { handle_file: (file) => ({ mock_file: file }) },
  };
  const fields = { duration: { min: 2, max: 14 }, steps: { min: 2, max: 40 } };
  const api = load(["generationInputs", "firstFrameSizing"], {
    state,
    settings: () => saved,
    $: (id) => fields[id],
    loraSpecs: () => loras,
    validateLoras: () => [
      { source: "author/style", strength: 0.75, enabled: true },
    ],
    customCapability: () => ({ enabled: true }),
    referenceCapability: () => ({ enabled: true, max_total: 12 }),
    referenceLimit: () => 9,
    MEDIA: { images: {}, audios: {}, videos: {} },
  });
  return { ...api, state, saved };
}
test("basic mode excludes reference assets and serializes ordinary LoRAs as JSON", () => {
  const fixture = inputFixture();
  fixture.state.images.push({ file: "unused.png" });
  const { input } = fixture.generationInputs();
  assert.equal(input.image_path.mock_file, "first.png");
  assert.equal(input.reference_images.length, 0);
  assert.equal(typeof input.custom_loras, "string");
  assert.equal(JSON.parse(input.custom_loras)[0].strength, 0.75);
});
test("mixed reference payload keeps media classes and excludes first/last frames", () => {
  const fixture = inputFixture({ mode: "reference" });
  for (const type of ["images", "audios", "videos"])
    fixture.state[type].push({ file: type });
  const { input } = fixture.generationInputs();
  assert.equal(input.image_path, null);
  assert.equal(input.last_image_path, null);
  assert.equal(input.reference_images[0].mock_file, "images");
  assert.equal(input.reference_audios[0].mock_file, "audios");
  assert.equal(input.reference_videos[0].mock_file, "videos");
});
for (const mode of ["basic", "reference"])
  test(`DMAD ${mode} payload retains the selected adapter and custom step count`, () => {
    const loras = { dmad: { steps: 4, sampler: "dmad" } };
    const fixture = inputFixture({ mode, loras });
    fixture.saved.lora = "dmad";
    fixture.saved.steps = 12;
    if (mode === "reference") fixture.state.images.push({ file: "reference.png" });
    const { input } = fixture.generationInputs();
    assert.equal(input.lora, "dmad");
    assert.equal(input.steps, 12);
    assert.equal(JSON.parse(input.custom_loras)[0].strength, 0.75);
    delete loras.dmad;
    assert.throws(() => fixture.generationInputs(), /Turbo LoRA is unavailable/);
  });
test("reference mode cannot submit an empty or audio-only request", () => {
  const fixture = inputFixture({ mode: "reference" });
  assert.throws(() => fixture.generationInputs(), /image or video/);
  fixture.state.audios.push({ file: "audio.wav" });
  assert.throws(() => fixture.generationInputs(), /audio-only/);
});
test("older deployment receives only its supported API parameters", () => {
  const { input } = inputFixture({ legacy: true }).generationInputs();
  assert.equal("mode" in input, false);
  assert.equal("custom_loras" in input, false);
  assert.equal("reference_images" in input, false);
});
test("unsafe output URLs are rejected and file paths are encoded", () => {
  const { outputURL } = load(["outputURL"], {
    location: { origin: "https://test.hf.space" },
  });
  assert.throws(() => outputURL({ url: "javascript:alert(1)" }));
  assert.equal(
    outputURL({ path: "/tmp/test video.mp4" }),
    "https://test.hf.space/gradio_api/file=%2Ftmp%2Ftest%20video.mp4",
  );
});

function samplingConfig({ ready = true, preferred = "larry_v4" } = {}) {
  const loras = {
    ...(ready
      ? {
          larry_v4: { label: "Larry v4", steps: 6 },
          lightx: { label: "LightX", steps: 4 },
          dmad: { label: "DMAD Full Critic (4-step)", steps: 4, sampler: "dmad" },
        }
      : {}),
    off: { label: "Off", steps: 28 },
  };
  const defaults = {
    loras,
    default_lora: ready ? preferred : "off",
    default_steps: loras[ready ? preferred : "off"].steps,
  };
  return {
    ...defaults,
    min_duration: 2,
    max_duration: 14,
    mode_settings: { basic: { ...defaults }, reference: { ...defaults } },
  };
}
function samplingFixture(config = samplingConfig()) {
  const media = { file: "keep-this-reference.png" };
  const state = {
    cfg: config,
    mode: "basic",
    modePreferences: {},
    startupSamplingPending: true,
    loras: [],
    images: [media],
    first: media,
  };
  const fields = {
    prompt: { value: "Default prompt" },
    seed: { value: 42 },
    canvas: {
      value: "wide",
      options: [{ value: "wide" }, { value: "square" }],
    },
    lora: { value: "off", options: [{ value: "off" }] },
    duration: { value: 5, min: 2, max: 14 },
    steps: { value: 28, min: 2, max: 40 },
    upsample: { checked: false },
    "auto-seed": { checked: false },
  };
  const api = load(
    [
      "startupSampling",
      "applyStartupSampling",
      "modeSettings",
      "loraSpecs",
      "setMode",
      "applySettings",
      "matchFirstFrameCanvas",
      "closestCanvas",
    ],
    {
      state,
      $: (id) => (fields[id] ??= { setAttribute() {} }),
      clamp: (value, min, max) => Math.max(min, Math.min(max, Number(value))),
      fillSelect: (id, entries, preferred) => {
        fields[id].options = entries.map(([value]) => ({ value }));
        fields[id].value = entries.some(([value]) => value === preferred)
          ? preferred
          : entries[0]?.[0];
      },
      referenceCapability: () => ({ enabled: true, experimental: true }),
      loraLimits: () => ({ max_count: 4 }),
      crypto: { randomUUID: () => "test-row" },
      renderLoras() {},
      updateSliders() {},
      updateLoraHint() {},
      persist() {},
      refreshRunState() {},
      toast() {},
    },
  );
  return { ...api, state, fields, media };
}
test("page entry migrates saved reference Off/28 to Turbo without discarding other settings", () => {
  const fixture = samplingFixture();
  fixture.applySettings(
    {
      mode: "reference",
      prompt: "Keep my scene",
      canvas: "square",
      duration: 12,
      seed: 123,
      lora: "off",
      steps: 28,
      upsample: true,
      autoSeed: true,
      custom_loras: [row()],
    },
    { restoreSampling: false },
  );
  fixture.applyStartupSampling();
  assert.equal(fixture.state.mode, "reference");
  assert.equal(fixture.fields.lora.value, "larry_v4");
  assert.equal(fixture.fields.steps.value, 6);
  assert.equal(fixture.fields.prompt.value, "Keep my scene");
  assert.equal(fixture.fields.canvas.value, "square");
  assert.equal(fixture.fields.duration.value, 12);
  assert.equal(fixture.fields.seed.value, 123);
  assert.equal(fixture.fields.upsample.checked, true);
  assert.equal(fixture.fields["auto-seed"].checked, true);
  assert.equal(fixture.state.loras[0].source, "author/model");
  assert.equal(fixture.state.images[0], fixture.media);
  assert.equal(fixture.state.first, fixture.media);
});
test("new visits start both modes with the server's accelerated defaults", () => {
  for (const mode of ["basic", "reference"]) {
    const fixture = samplingFixture();
    fixture.setMode(mode, false);
    fixture.applyStartupSampling();
    assert.equal(fixture.fields.lora.value, "larry_v4");
    assert.equal(fixture.fields.steps.value, 6);
    assert.equal(fixture.fields.upsample.checked, false);
  }
});
test("a temporary Off-only loading config does not prevent later Turbo defaults", () => {
  const fixture = samplingFixture(samplingConfig({ ready: false }));
  fixture.setMode("reference", false);
  fixture.applyStartupSampling();
  assert.equal(fixture.fields.lora.value, "off");
  assert.equal(fixture.state.startupSamplingPending, true);
  fixture.state.modePreferences.basic = { lora: "off", steps: 28, duration: 9 };
  fixture.state.cfg = samplingConfig();
  fixture.applySettings({ mode: "reference", lora: "off", steps: 28 });
  fixture.applyStartupSampling();
  assert.equal(fixture.fields.lora.value, "larry_v4");
  assert.equal(fixture.fields.steps.value, 6);
  assert.equal(fixture.state.modePreferences.basic.lora, "larry_v4");
  assert.equal(fixture.state.modePreferences.basic.duration, 9);
  assert.equal(fixture.state.startupSamplingPending, false);
});
test("manual Off and step choices survive mode switches and config refresh within the page", () => {
  const fixture = samplingFixture();
  fixture.setMode("reference", false);
  fixture.applyStartupSampling();
  fixture.fields.lora.value = "off";
  fixture.fields.steps.value = 32;
  fixture.setMode("basic");
  assert.equal(fixture.fields.lora.value, "larry_v4");
  fixture.setMode("reference");
  assert.equal(fixture.fields.lora.value, "off");
  assert.equal(fixture.fields.steps.value, 32);
  fixture.applySettings({ mode: "reference", lora: "off", steps: 32 });
  fixture.applyStartupSampling();
  assert.equal(fixture.fields.lora.value, "off");
  assert.equal(fixture.fields.steps.value, 32);
});
for (const preferred of ["lightx", "dmad"])
  test(`startup respects server Turbo ${preferred} and its own step recommendation`, () => {
    const fixture = samplingFixture(samplingConfig({ preferred }));
    fixture.applySettings(
      { mode: "reference", lora: "off", steps: 28 },
      { restoreSampling: false },
    );
    fixture.applyStartupSampling();
    assert.equal(fixture.fields.lora.value, preferred);
    assert.equal(fixture.fields.steps.value, 4);
  });
test("DMAD hints explain optional steps without overwriting manual choices", () => {
  const { fields, state } = samplingFixture();
  fields.lora.value = "dmad";
  fields.steps.value = 12;
  fields["lora-hint"] = {};
  fields["suggest-steps"] = {};
  let persisted = 0;
  const api = load(["modeSettings", "loraSpecs", "updateLoraHint", "suggestSteps"], {
    state,
    $: (id) => fields[id],
    updateSliders() {},
    persist() { persisted++; },
  });
  api.updateLoraHint();
  assert.match(fields["lora-hint"].textContent, /Suggested: 4 steps · Current: 12/);
  assert.match(fields["lora-hint"].textContent, /8 or 12 steps/);
  assert.match(fields["lora-hint"].textContent, /keyframe use is experimental/);
  assert.equal(fields.steps.value, 12);
  assert.equal(persisted, 0);
  api.suggestSteps();
  assert.equal(fields.steps.value, 4);
  assert.equal(persisted, 1);
  state.mode = "reference";
  fields.steps.value = 8;
  api.updateLoraHint();
  assert.equal(fields.steps.value, 8);
  assert.match(fields["lora-hint"].textContent, /Turbo quality with references is unverified/);
  fields.lora.value = "larry_v4";
  api.updateLoraHint();
  assert.doesNotMatch(fields["lora-hint"].textContent, /8 or 12|DMAD/);
});
test("a deliberate sampling choice while loading is not overwritten when Turbo appears", () => {
  const fixture = samplingFixture(samplingConfig({ ready: false }));
  fixture.setMode("reference", false);
  fixture.state.startupSamplingPending = false;
  fixture.fields.steps.value = 30;
  fixture.state.cfg = samplingConfig();
  fixture.applySettings({ mode: "reference", lora: "off", steps: 30 });
  fixture.applyStartupSampling();
  assert.equal(fixture.fields.lora.value, "off");
  assert.equal(fixture.fields.steps.value, 30);
});

const aspectCanvases = [
  "960x544 · 16:9 fast", "1024x576 · 16:9 fast", "544x960 · 9:16 fast",
  "768x768 · 1:1 full", "544x544 · 1:1 fast", "768x576 · 4:3 fast",
  "576x768 · 3:4 fast", "1152x512 · 21:9 fast",
];

test("first-frame matching finds the nearest ratio and uses the smaller preset on ties", () => {
  const { closestCanvas } = load(["closestCanvas"]);
  for (const [w, h, expected] of [
    [1920, 1080, aspectCanvases[1]], [1080, 1920, aspectCanvases[2]],
    [2000, 2000, aspectCanvases[4]], [4000, 3000, aspectCanvases[5]],
    [3000, 4000, aspectCanvases[6]], [2400, 1000, aspectCanvases[7]],
    [6000, 4000, aspectCanvases[5]],
  ]) assert.equal(closestCanvas(w, h, aspectCanvases), expected);
  assert.equal(closestCanvas(0, 100, aspectCanvases), null);
  assert.equal(closestCanvas(100, 100, ["Loading…", "0x100", "100x0"]), null);
});

function frameFixture() {
  const state = { mode: "basic", cfg: { canvases: aspectCanvases }, busy: false,
    first: { file: { name: "first.jpg" }, url: "blob:first", matchCanvasPending: true }, last: null };
  const fields = { canvas: { value: aspectCanvases[0] } }, images = [], messages = [];
  for (const key of ["first", "last"]) fields["dz-" + key] = {
    querySelector: (selector) => selector === ".remove" ? {} : null,
    querySelectorAll: () => [], classList: { toggle() {} }, prepend() {}, append() {},
  };
  const api = load(["closestCanvas", "firstFrameSizing", "matchFirstFrameCanvas", "chooseCanvasManually", "renderFrame"], {
    state, $: (id) => fields[id], persist() {}, refreshRunState() {}, toast: (value) => messages.push(value),
    make: (tag) => { const el = {}; if (tag === "img") images.push(el); return el; },
  });
  return { ...api, state, fields, images, messages };
}

test("first-frame sizing defers until config is ready and respects later manual selections", () => {
  const f = frameFixture();
  f.state.cfg = null;
  f.renderFrame("first");
  Object.assign(f.images[0], { naturalWidth: 3000, naturalHeight: 4000 });
  f.images[0].onload();
  assert.equal(f.state.first.matchCanvasPending, true);
  f.state.cfg = { canvases: aspectCanvases };
  f.matchFirstFrameCanvas();
  assert.equal(f.fields.canvas.value, aspectCanvases[6]);
  f.fields.canvas.value = aspectCanvases[4];
  f.chooseCanvasManually();
  f.matchFirstFrameCanvas();
  f.images[0].onload();
  assert.equal(f.fields.canvas.value, aspectCanvases[4]);
  assert.equal(f.messages.length, 1);
});

test("stale first-frame loads and last-frame previews cannot override the current canvas", () => {
  const f = frameFixture();
  f.renderFrame("first");
  const old = f.images[0];
  f.state.first = { file: { name: "replacement.jpg" }, url: "blob:new", matchCanvasPending: true };
  f.renderFrame("first");
  Object.assign(old, { naturalWidth: 3000, naturalHeight: 4000 });
  old.onload();
  assert.equal(f.state.first.dimensions, undefined);
  Object.assign(f.images[1], { naturalWidth: 1000, naturalHeight: 1000 });
  f.images[1].onload();
  assert.equal(f.fields.canvas.value, aspectCanvases[4]);
  f.state.last = { file: { name: "last.jpg" }, url: "blob:last" };
  f.renderFrame("last");
  assert.equal(f.images[2].onload, undefined);
  f.state.first = null;
  old.onload();
  assert.equal(f.fields.canvas.value, aspectCanvases[4]);
});

test("manual choice before image decoding and failed previews leave the canvas usable", () => {
  const f = frameFixture();
  f.renderFrame("first");
  assert.equal(f.firstFrameSizing(), true);
  f.chooseCanvasManually();
  Object.assign(f.images[0], { naturalWidth: 3000, naturalHeight: 4000 });
  f.images[0].onload();
  assert.equal(f.fields.canvas.value, aspectCanvases[0]);
  assert.equal(f.firstFrameSizing(), false);
  f.state.first.matchCanvasPending = true;
  delete f.state.first.dimensions;
  f.images[0].onerror();
  assert.equal(f.firstFrameSizing(), false);
  assert.match(f.messages.at(-1), /Choose Canvas manually/);
});

test("an explicit Reference canvas choice also cancels a pending Basic auto-match", () => {
  const f = frameFixture();
  f.state.mode = "reference";
  f.fields.canvas.value = aspectCanvases[4];
  f.chooseCanvasManually();
  f.state.first.dimensions = [1080, 1920];
  f.state.mode = "basic";
  f.matchFirstFrameCanvas();
  assert.equal(f.fields.canvas.value, aspectCanvases[4]);
});

test("pending Basic matching never changes Reference mode and is applied once on return", () => {
  const f = samplingFixture();
  f.state.cfg.canvases = aspectCanvases;
  f.state.first = { matchCanvasPending: true, dimensions: [1080, 1920] };
  f.setMode("reference");
  assert.equal(f.fields.canvas.value, "wide");
  f.setMode("basic");
  assert.equal(f.fields.canvas.value, aspectCanvases[2]);
  f.fields.canvas.value = aspectCanvases[4];
  f.setMode("reference");
  f.setMode("basic");
  assert.equal(f.fields.canvas.value, aspectCanvases[4]);
});

test("generation cannot submit Basic mode before the automatic first-frame choice is ready", () => {
  const f = inputFixture();
  f.state.first.matchCanvasPending = true;
  assert.throws(() => f.generationInputs(), /finish loading/);
  f.state.first.matchCanvasPending = false;
  assert.equal(f.generationInputs().input.canvas, f.saved.canvas);
});
