const Database = require('better-sqlite3');
const path = require('path');
const sqlite_vss = require('sqlite-vss');
const { dimensions } = require('./embeddings');

const DB_PATH = path.join(__dirname, '..', 'rag.db');
const db = new Database(DB_PATH);

// WAL mode
db.pragma('journal_mode = WAL');

// Load sqlite-vss extension
sqlite_vss.load(db);

const DIM = dimensions(); // 384 for all-MiniLM-L6-v2

// ── Schema ────────────────────────────────────────────────────

db.exec(`
  CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    original_name TEXT NOT NULL,
    page_count INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0,
    file_size INTEGER DEFAULT 0,
    uploaded_at TEXT DEFAULT (datetime('now'))
  );

  CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
  );

  CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
  );

  CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
  CREATE INDEX IF NOT EXISTS idx_chat_doc ON chat_history(doc_id);
`);

// ── Vector Table (sqlite-vss) ─────────────────────────────────

try {
  db.exec(`CREATE VIRTUAL TABLE IF NOT EXISTS vss_chunks USING vss0(embedding(${DIM}))`);
  console.log(`📊 Vector table ready (${DIM} dimensions)`);
} catch (err) {
  console.log('Vector table:', err.message);
}

// ── Prepared Statements ───────────────────────────────────────

const stmts = {
  // Documents
  insertDoc: db.prepare(`
    INSERT INTO documents (id, filename, original_name, page_count, chunk_count, file_size)
    VALUES (@id, @filename, @original_name, @page_count, @chunk_count, @file_size)
  `),
  getDoc: db.prepare(`SELECT * FROM documents WHERE id = ?`),
  getAllDocs: db.prepare(`SELECT * FROM documents ORDER BY uploaded_at DESC`),
  deleteDoc: db.prepare(`DELETE FROM documents WHERE id = ?`),

  // Chunks
  insertChunk: db.prepare(`
    INSERT INTO chunks (doc_id, chunk_index, content, token_count)
    VALUES (@doc_id, @chunk_index, @content, @token_count)
  `),
  getChunksByDoc: db.prepare(`SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index`),
  getChunkById: db.prepare(`SELECT * FROM chunks WHERE id = ?`),
  deleteChunksByDoc: db.prepare(`DELETE FROM chunks WHERE doc_id = ?`),

  // Chat History
  insertChat: db.prepare(`
    INSERT INTO chat_history (doc_id, role, content)
    VALUES (@doc_id, @role, @content)
  `),
  getChatHistory: db.prepare(`
    SELECT role, content, created_at FROM chat_history
    WHERE doc_id = ? ORDER BY created_at ASC
  `),
  deleteChatByDoc: db.prepare(`DELETE FROM chat_history WHERE doc_id = ?`),
};

// ── Vector Operations ─────────────────────────────────────────

/**
 * Insert a vector into the vss_chunks table.
 * @param {number} chunkId - The chunks table row ID
 * @param {Float32Array} vector - 384-dim embedding
 */
function insertVector(chunkId, vector) {
  const jsonVec = JSON.stringify(Array.from(vector));
  db.prepare(`INSERT INTO vss_chunks(rowid, embedding) VALUES (?, ?)`).run(chunkId, jsonVec);
}

/**
 * Search for similar vectors using sqlite-vss.
 * @param {Float32Array} queryVector - 384-dim embedding of the query
 * @param {object} opts - { topK, docId }
 * @returns {Array<{ rowid: number, distance: number }>}
 */
function searchVectors(queryVector, opts = {}) {
  const { topK = 5, docId } = opts;
  const jsonQuery = JSON.stringify(Array.from(queryVector));

  // sqlite-vss requires LIMIT on vss_search queries
  // We fetch more candidates, then filter by docId in JS
  const candidateLimit = docId ? topK * 10 : topK;

  const candidates = db.prepare(`
    SELECT rowid, distance
    FROM vss_chunks
    WHERE vss_search(embedding, ?)
    ORDER BY distance
    LIMIT ?
  `).all(jsonQuery, candidateLimit);

  if (!docId) return candidates.slice(0, topK);

  // Filter by doc_id via chunks table
  const validDocIds = new Set(
    stmts.getChunksByDoc.all(docId).map((c) => c.id)
  );

  return candidates
    .filter((c) => validDocIds.has(c.rowid))
    .slice(0, topK);
}

/**
 * Get vector count.
 */
function vectorCount() {
  try {
    return db.prepare('SELECT count(*) as cnt FROM vss_chunks').get().cnt;
  } catch {
    return 0;
  }
}

module.exports = { db, stmts, insertVector, searchVectors, vectorCount };
