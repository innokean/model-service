import assert from "node:assert/strict";
import { join } from "node:path";
import { describe, it } from "node:test";
import { loadConfig } from "./config/loader.ts";
import { repoRoot } from "./config/paths.ts";
import { parseImageGenerationRequest } from "./images.ts";

describe("parseImageGenerationRequest", () => {
  const cfg = loadConfig(join(repoRoot, "config/host.json"));
  const none = new Map<string, string>();

  it("defaults omitted model to first binding, size to 1024x1024, n to 1, response_format to b64_json", () => {
    const req = parseImageGenerationRequest({ prompt: "a red apple" }, cfg, none);
    assert.equal(req.publicId, "qwen-image-21");
    assert.equal(req.entry.id, "qwen-image-21");
    assert.equal(req.prompt, "a red apple");
    assert.equal(req.width, 1024);
    assert.equal(req.height, 1024);
    assert.equal(req.n, 1);
    assert.equal(req.responseFormat, "b64_json");
    assert.equal(req.seed, undefined);
  });

  it("accepts explicit model, size, n, url response_format, seed, and ignores benign OpenAI fields", () => {
    const req = parseImageGenerationRequest(
      {
        model: "qwen-image-21-turbo",
        prompt: "mountain sunrise",
        size: "768x512",
        n: 3,
        response_format: "url",
        seed: 42,
        quality: "standard",
        style: "vivid",
        user: "tester",
        output_format: "png",
      },
      cfg,
      none,
    );
    assert.equal(req.publicId, "qwen-image-21-turbo");
    assert.equal(req.width, 768);
    assert.equal(req.height, 512);
    assert.equal(req.n, 3);
    assert.equal(req.responseFormat, "url");
    assert.equal(req.seed, 42);
  });

  it("rejects unknown models, unavailable models, oversize dimensions, bad fields, and unsupported wire flags", () => {
    assert.throws(
      () => parseImageGenerationRequest({ model: "dall-e-3", prompt: "hi" }, cfg, none),
      (e: { status?: number; message?: string }) => e.status === 404 && /available: qwen-image-21/.test(e.message ?? ""),
    );

    const unavail = new Map([["qwen-image-21", "missing weights"]]);
    assert.throws(
      () => parseImageGenerationRequest({ model: "qwen-image-21", prompt: "hi" }, cfg, unavail),
      (e: { status?: number; message?: string }) => e.status === 503 && /missing weights/.test(e.message ?? ""),
    );

    assert.throws(
      () => parseImageGenerationRequest({ prompt: "   " }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    const sdEntry = cfg.enabled["qwen-image-21"];
    if (!sdEntry || sdEntry.adapter !== "sd-recipe") throw new Error("qwen-image-21 must be an enabled sd-recipe");
    const maxPixels = sdEntry.limits.maxPixels;
    const oversideSide = Math.ceil(Math.sqrt(maxPixels)) + 1;
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", size: `${oversideSide}x${oversideSide}` }, cfg, none),
      (e: { status?: number; message?: string }) => e.status === 400 && new RegExp(`limit of ${maxPixels} pixels`).test(e.message ?? ""),
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", size: "32x32" }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", n: 0 }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", response_format: "webp" }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", stream: true }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", partial_images: 2 }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", output_format: "jpeg" }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
    assert.throws(
      () => parseImageGenerationRequest({ prompt: "hi", seed: 1.5 }, cfg, none),
      (e: { status?: number }) => e.status === 400,
    );
  });
});
