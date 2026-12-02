// The size limit for a model download that has no declared size: a
// `loadModel` card without `assets.onnx.bytes`, and the worker's own fetch
// of `modelUrl`. 128 MiB, about 28 times the released model (4,741,716
// bytes). A leaf module, so the worker gets the constant without the
// loader. Re-exported from model_loader.ts (the public name).
export const MAX_UNSIZED_MODEL_BYTES = 128 * 1024 * 1024;
