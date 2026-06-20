const axios = require('axios');

/**
 * RAG (Retrieval Augmented Generation) pipeline.
 *
 * Flow:
 * 1. User asks a question
 * 2. Embed the question → vector
 * 3. Search similar vectors in sqlite-vss (top-K)
 * 4. Get chunk content for matched vectors
 * 5. Build prompt: system context + relevant chunks + user question
 * 6. Send to LLM API (OpenAI-compatible format)
 * 7. Return the response
 */

const SYSTEM_PROMPT = `You are a helpful assistant that answers questions based on the provided document context.

Rules:
- Answer ONLY based on the context provided below
- If the context doesn't contain enough information, say so honestly
- Be concise and direct
- Quote relevant parts of the document when helpful
- If the question is in Indonesian, answer in Indonesian
- If the question is in English, answer in English`;

/**
 * Build the RAG prompt with retrieved context.
 * @param {string} question
 * @param {Array<{ content: string, distance: number }>} relevantChunks
 * @returns {Array<{ role: string, content: string }>}
 */
function buildMessages(question, relevantChunks) {
  const context = relevantChunks
    .map((c, i) => {
      // Convert L2 distance to similarity (0-100%)
      // L2 distance: 0 = identical, larger = more different
      const similarity = Math.max(0, Math.round((1 / (1 + c.distance)) * 100));
      return `[${i + 1}] (similarity: ${similarity}%)\n${c.content}`;
    })
    .join('\n\n---\n\n');

  return [
    { role: 'system', content: SYSTEM_PROMPT },
    {
      role: 'system',
      content: `Document Context:\n\n${context}`,
    },
    { role: 'user', content: question },
  ];
}

/**
 * Call LLM API (OpenAI-compatible format).
 * @param {Array} messages
 * @param {object} config
 * @returns {Promise<string>}
 */
async function callLLM(messages, config) {
  const {
    apiUrl = process.env.LLM_API_URL || 'https://api.openai.com/v1/chat/completions',
    apiKey = process.env.LLM_API_KEY || '',
    model = process.env.LLM_MODEL || 'gpt-3.5-turbo',
    maxTokens = parseInt(process.env.LLM_MAX_TOKENS || '1024'),
    temperature = parseFloat(process.env.LLM_TEMPERATURE || '0.3'),
  } = config || {};

  const headers = { 'Content-Type': 'application/json' };
  if (apiKey) headers['Authorization'] = `Bearer ${apiKey}`;

  try {
    const { data } = await axios.post(
      apiUrl,
      {
        model,
        messages,
        max_tokens: maxTokens,
        temperature,
        stream: false,
      },
      { headers, timeout: 60000 }
    );

    return data.choices?.[0]?.message?.content || 'No response from AI.';
  } catch (err) {
    if (err.response) {
      const status = err.response.status;
      const detail = err.response.data?.error?.message || JSON.stringify(err.response.data);
      throw new Error(`LLM API error (${status}): ${detail}`);
    }
    throw new Error(`LLM API connection error: ${err.message}`);
  }
}

/**
 * Run the full RAG pipeline with vector search.
 * @param {string} question
 * @param {string} docId
 * @param {object} llmConfig
 * @returns {Promise<{ answer: string, sources: Array }>}
 */
async function ask(question, docId, llmConfig = {}) {
  const { embed } = require('./embeddings');
  const { searchVectors, stmts } = require('./db');

  // 1. Embed the question
  const queryVector = await embed(question);

  // 2. Search similar vectors
  const matches = searchVectors(queryVector, { docId, topK: 5 });

  if (matches.length === 0) {
    return {
      answer: 'Tidak ada konten yang relevan ditemukan dalam dokumen untuk menjawab pertanyaan ini.',
      sources: [],
    };
  }

  // 3. Get chunk content for matches
  const relevantChunks = matches
    .map((m) => {
      const chunk = stmts.getChunkById.get(m.rowid);
      if (!chunk) return null;
      return {
        content: chunk.content,
        distance: m.distance,
      };
    })
    .filter(Boolean);

  // 4. Build messages and call LLM
  const messages = buildMessages(question, relevantChunks);
  const answer = await callLLM(messages, llmConfig);

  // 5. Return answer with sources
  return {
    answer,
    sources: relevantChunks.map((c) => ({
      content: c.content.substring(0, 200) + (c.content.length > 200 ? '...' : ''),
      similarity: Math.max(0, Math.round((1 / (1 + c.distance)) * 100)) + '%',
    })),
  };
}

module.exports = { ask, buildMessages, callLLM };
