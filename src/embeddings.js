/**
 * Embedding module using local ONNX model (all-MiniLM-L6-v2).
 *
 * - 384 dimensions
 * - Runs on CPU (no GPU needed)
 * - ~80MB model (downloaded once, cached)
 * - ~50ms per embedding on server CPU
 * - Free, no API key needed
 */

let extractor = null;
let modelLoading = false;
let modelReady = false;

const MODEL_NAME = 'Xenova/all-MiniLM-L6-v2';
const VECTOR_DIM = 384;

/**
 * Lazy-load the embedding model.
 * First call downloads ~80MB, subsequent calls use cache.
 */
async function getModel() {
  if (modelReady) return extractor;
  if (modelLoading) {
    // Wait for existing load to finish
    while (modelLoading) {
      await new Promise((r) => setTimeout(r, 100));
    }
    return extractor;
  }

  modelLoading = true;
  try {
    const { pipeline } = require('@xenova/transformers');
    console.log('🔄 Loading embedding model (first time downloads ~80MB)...');
    extractor = await pipeline('feature-extraction', MODEL_NAME);
    modelReady = true;
    console.log('✅ Embedding model loaded');
    return extractor;
  } finally {
    modelLoading = false;
  }
}

/**
 * Generate embedding vector for a text.
 * @param {string} text
 * @returns {Promise<Float32Array>} 384-dimensional vector
 */
async function embed(text) {
  const model = await getModel();
  const result = await model(text, { pooling: 'mean', normalize: true });
  return result.data;
}

/**
 * Generate embeddings for multiple texts (batch).
 * @param {string[]} texts
 * @returns {Promise<Float32Array[]>}
 */
async function embedBatch(texts) {
  const model = await getModel();
  const results = [];
  for (const text of texts) {
    const result = await model(text, { pooling: 'mean', normalize: true });
    results.push(result.data);
  }
  return results;
}

/**
 * Check if model is loaded.
 */
function isReady() {
  return modelReady;
}

/**
 * Get vector dimensions.
 */
function dimensions() {
  return VECTOR_DIM;
}

module.exports = { embed, embedBatch, isReady, dimensions, getModel };
