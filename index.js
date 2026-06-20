require('dotenv').config();

const express = require('express');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const { v4: uuidv4 } = require('uuid');
const { db, stmts, insertVector, searchVectors, vectorCount } = require('./src/db');
const { processPDF } = require('./src/pdf');
const { embed, embedBatch, getModel } = require('./src/embeddings');
const { ask } = require('./src/rag');

const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// ── File Upload Config ────────────────────────────────────────

const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });

const storage = multer.diskStorage({
  destination: uploadDir,
  filename: (req, file, cb) => {
    const unique = uuidv4().slice(0, 8);
    cb(null, `${unique}_${file.originalname}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 20 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'application/pdf') {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are allowed'));
    }
  },
});

// ── API Routes ────────────────────────────────────────────────

// Upload PDF
app.post('/api/upload', upload.single('pdf'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No PDF file uploaded' });
    }

    const docId = uuidv4();
    const filePath = req.file.path;

    console.log(`📄 Processing: ${req.file.originalname} (${(req.file.size / 1024).toFixed(0)}KB)`);

    // Parse and chunk PDF
    const { pages, chunks } = await processPDF(filePath);

    if (chunks.length === 0) {
      fs.unlinkSync(filePath);
      return res.status(400).json({ error: 'Could not extract text from PDF. Is it a scanned image?' });
    }

    // Save document to DB
    stmts.insertDoc.run({
      id: docId,
      filename: req.file.filename,
      original_name: req.file.originalname,
      page_count: pages,
      chunk_count: chunks.length,
      file_size: req.file.size,
    });

    // Save chunks to DB and generate embeddings
    console.log(`  🔢 Generating embeddings for ${chunks.length} chunks...`);

    const insertChunks = db.transaction((chunks) => {
      const insertedIds = [];
      for (const chunk of chunks) {
        const result = stmts.insertChunk.run({
          doc_id: docId,
          chunk_index: chunk.index,
          content: chunk.content,
          token_count: chunk.tokenCount,
        });
        insertedIds.push(result.lastInsertRowid);
      }
      return insertedIds;
    });

    const chunkIds = insertChunks(chunks);

    // Generate embeddings and insert into vector table
    const texts = chunks.map((c) => c.content);
    const vectors = await embedBatch(texts);

    for (let i = 0; i < chunkIds.length; i++) {
      insertVector(chunkIds[i], vectors[i]);
    }

    console.log(`✅ ${req.file.originalname}: ${pages} pages, ${chunks.length} chunks, ${chunks.length} vectors`);

    res.json({
      success: true,
      document: {
        id: docId,
        name: req.file.originalname,
        pages,
        chunks: chunks.length,
        size: req.file.size,
      },
    });
  } catch (err) {
    console.error('Upload error:', err.message);
    if (req.file && fs.existsSync(req.file.path)) fs.unlinkSync(req.file.path);
    res.status(500).json({ error: err.message });
  }
});

// List documents
app.get('/api/documents', (req, res) => {
  const docs = stmts.getAllDocs.all();
  res.json(docs);
});

// Delete document
app.delete('/api/documents/:id', (req, res) => {
  const doc = stmts.getDoc.get(req.params.id);
  if (!doc) return res.status(404).json({ error: 'Document not found' });

  // Delete file
  const filePath = path.join(uploadDir, doc.filename);
  if (fs.existsSync(filePath)) fs.unlinkSync(filePath);

  // Delete from DB (vss_chunks rows auto-deleted via rowid reference)
  stmts.deleteChatByDoc.run(doc.id);
  stmts.deleteChunksByDoc.run(doc.id);
  stmts.deleteDoc.run(doc.id);

  res.json({ success: true });
});

// Ask a question (RAG with vector search)
app.post('/api/ask', async (req, res) => {
  try {
    const { question, docId } = req.body;

    if (!question) return res.status(400).json({ error: 'Question is required' });
    if (!docId) return res.status(400).json({ error: 'Document ID is required' });

    const doc = stmts.getDoc.get(docId);
    if (!doc) return res.status(404).json({ error: 'Document not found' });

    // Save user message to history
    stmts.insertChat.run({ doc_id: docId, role: 'user', content: question });

    // Run RAG pipeline (vector search + LLM)
    const llmConfig = {
      apiUrl: process.env.LLM_API_URL,
      apiKey: process.env.LLM_API_KEY,
      model: process.env.LLM_MODEL,
      maxTokens: parseInt(process.env.LLM_MAX_TOKENS || '1024'),
      temperature: parseFloat(process.env.LLM_TEMPERATURE || '0.3'),
    };

    const result = await ask(question, docId, llmConfig);

    // Save assistant response to history
    stmts.insertChat.run({ doc_id: docId, role: 'assistant', content: result.answer });

    res.json(result);
  } catch (err) {
    console.error('Ask error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// Get chat history
app.get('/api/chat/:docId', (req, res) => {
  const history = stmts.getChatHistory.all(req.params.docId);
  res.json(history);
});

// Clear chat history
app.delete('/api/chat/:docId', (req, res) => {
  stmts.deleteChatByDoc.run(req.params.docId);
  res.json({ success: true });
});

// Stats
app.get('/api/stats', async (req, res) => {
  const docs = stmts.getAllDocs.all();

  res.json({
    documents: docs.length,
    totalChunks: db.prepare('SELECT count(*) as cnt FROM chunks').get().cnt,
    vectorCount: vectorCount(),
    embeddingModel: 'Xenova/all-MiniLM-L6-v2',
    embeddingDim: 384,
    searchType: 'sqlite-vss (vector similarity)',
    llmConfigured: !!(process.env.LLM_API_KEY || process.env.LLM_API_URL),
    llmModel: process.env.LLM_MODEL || 'not configured',
  });
});

// Health check
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', uptime: process.uptime() });
});

// ── Start Server ──────────────────────────────────────────────

const PORT = process.env.PORT || 3020;

// Pre-load embedding model
getModel().then(() => {
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`\n🤖 RAG App running at http://localhost:${PORT}`);
    console.log(`📊 Search: sqlite-vss (vector similarity, 384-dim)`);
    console.log(`🧠 Embedding: Xenova/all-MiniLM-L6-v2 (local ONNX)`);
    console.log(`🔧 LLM: ${process.env.LLM_MODEL || 'not configured'}\n`);
  });
});
