const fs = require('fs');
const pdf = require('pdf-parse');

/**
 * Parse PDF and split into chunks for RAG.
 *
 * Strategy: split by paragraphs, then merge small paragraphs up to maxChunkSize.
 * Each chunk overlaps with the next by `overlapSize` characters for context continuity.
 */

const DEFAULT_OPTIONS = {
  maxChunkSize: 1000,   // Max characters per chunk
  overlapSize: 100,     // Overlap between chunks
  minChunkSize: 50,     // Ignore chunks smaller than this
};

/**
 * Extract text from a PDF file.
 * @param {string} filePath - Path to the PDF file
 * @returns {Promise<{ text: string, pages: number }>}
 */
async function extractText(filePath) {
  const buffer = fs.readFileSync(filePath);
  const data = await pdf(buffer);
  return {
    text: data.text,
    pages: data.numpages || 0,
  };
}

/**
 * Split text into overlapping chunks.
 * @param {string} text
 * @param {object} opts
 * @returns {Array<{ content: string, index: number, tokenCount: number }>}
 */
function chunkText(text, opts = {}) {
  const { maxChunkSize, overlapSize, minChunkSize } = { ...DEFAULT_OPTIONS, ...opts };

  // Normalize whitespace
  const normalized = text
    .replace(/\r\n/g, '\n')
    .replace(/\t/g, ' ')
    .replace(/ +/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  if (!normalized) return [];

  // Split by double newline (paragraphs)
  const paragraphs = normalized.split(/\n\n+/);

  const chunks = [];
  let current = '';

  for (const para of paragraphs) {
    const trimmed = para.trim();
    if (!trimmed) continue;

    // If adding this paragraph exceeds max size, save current and start new
    if (current && (current.length + trimmed.length + 2) > maxChunkSize) {
      if (current.length >= minChunkSize) {
        chunks.push(current.trim());
      }
      // Start new chunk with overlap from end of previous
      const overlap = current.length > overlapSize
        ? current.slice(-overlapSize)
        : '';
      current = overlap + '\n\n' + trimmed;
    } else {
      current = current ? current + '\n\n' + trimmed : trimmed;
    }

    // If a single paragraph is too long, split by sentences
    while (current.length > maxChunkSize) {
      const splitPoint = findSplitPoint(current, maxChunkSize);
      if (splitPoint > 0) {
        chunks.push(current.slice(0, splitPoint).trim());
        const overlap = splitPoint > overlapSize
          ? current.slice(splitPoint - overlapSize, splitPoint)
          : '';
        current = overlap + current.slice(splitPoint);
      } else {
        break;
      }
    }
  }

  // Don't forget the last chunk
  if (current.trim().length >= minChunkSize) {
    chunks.push(current.trim());
  }

  return chunks.map((content, index) => ({
    content,
    index,
    tokenCount: estimateTokens(content),
  }));
}

/**
 * Find a good split point (sentence boundary or word boundary).
 */
function findSplitPoint(text, maxSize) {
  // Try to split at sentence boundary
  const sentenceEnd = text.lastIndexOf('. ', maxSize);
  if (sentenceEnd > maxSize * 0.5) return sentenceEnd + 1;

  // Try newline
  const newline = text.lastIndexOf('\n', maxSize);
  if (newline > maxSize * 0.5) return newline;

  // Fall back to word boundary
  const space = text.lastIndexOf(' ', maxSize);
  if (space > maxSize * 0.3) return space;

  return maxSize;
}

/**
 * Rough token estimate (1 token ≈ 4 chars for English, ~2 chars for CJK).
 */
function estimateTokens(text) {
  return Math.ceil(text.length / 3.5);
}

/**
 * Process a PDF file: extract text, chunk, and return results.
 * @param {string} filePath
 * @param {object} opts
 * @returns {Promise<{ text: string, pages: number, chunks: Array }>}
 */
async function processPDF(filePath, opts = {}) {
  const { text, pages } = await extractText(filePath);
  const chunks = chunkText(text, opts);
  return { text, pages, chunks };
}

module.exports = { extractText, chunkText, processPDF, estimateTokens };
