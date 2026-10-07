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
function inputFixture({ mode = "basic", legacy = false } = {}) {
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
  const api = load(["generationInputs"], {
    state,
    settings: () => saved,
    $: (id) => fields[id],
    loraSpecs: () => ({ off: {} }),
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
