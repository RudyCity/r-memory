import { RMemory, LocalTextEmbeddingProvider } from '../dist/index.js';

function cosineDistance(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 1;
  return 1 - dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function runUltimateDemo() {
  console.log('Menginisialisasi RMemory untuk Ultimate Demo (v3.0.0)...');
  const provider = new LocalTextEmbeddingProvider({ dtype: 'q8' }); // 8-bit model

  const memory = new RMemory({
    dbPath: 'ultimate_memories.db',
    collectionName: 'ult_chunks',
    embeddingProvider: provider
  });

  memory.clear();
  for (const doc of memory.listDocuments()) memory.deleteDocument(doc.id);

  // 1. BATCH EMBEDDING INGESTION
  console.log('\n--- ⚡ 1. VERIFIKASI BATCH EMBEDDING INGESTION ---');
  console.time('Waktu Ingestion (Batch)');
  const parentText = `
R-Memory versi 3.0.0 dirilis dengan arsitektur mesin memori baru.
Fitur baru meliputi Fusion Recall (vektor x1.7 + hibrida) untuk ranking yang lebih akurat.
Selain itu, terdapat Rooms untuk memori bersama multi-agen dan Privacy Filter untuk masking secret.
Dan fitur Memory Consolidation mengelompokkan memori serupa untuk dirangkum oleh LLM.
  `.trim();

  const chunkIds = await memory.addDocument({
    pathOrBuffer: Buffer.from(parentText, 'utf-8'),
    type: 'txt',
    parentChild: true,
    parentChunkSize: 150,
    chunkSize: 60,
    metadata: { doc: 'v3-release' }
  });
  console.timeEnd('Waktu Ingestion (Batch)');
  console.log(`Berhasil mengimpor ${chunkIds.length} chunks.`);

  // 2. SEMANTIC CACHE
  console.log('\n--- 💾 2. VERIFIKASI SEMANTIC CACHE ---');
  const qCache = 'Fitur apa saja yang ada di versi 3.0.0?';
  const mockLLMResponse = 'Versi 3.0.0 mendukung Fusion Recall, Rooms, Privacy Filter, dan Consolidation.';

  console.log('Menyimpan respons LLM ke Semantic Cache...');
  await memory.setSemanticCache(qCache, mockLLMResponse, 60);

  const queriesToTest = [
    'Fitur apa saja yang ada di versi 3.0.0?', // Same
    'Fitur baru apa saja di versi 3.0.0?',     // Paraphrase 1
    'Apa yang baru di r-memory v3.0.0?'        // Paraphrase 2
  ];

  for (const q of queriesToTest) {
    const hit = await memory.getSemanticCache(q, 0.35); // Allow large threshold for testing
    console.log(`- Query: "${q}" | Hit (threshold 0.35): ${hit ? 'YA 🎉' : 'TIDAK'}`);
  }

  // 3. RECENCY (SALIENCE + RECENCY BOOSTS)
  console.log('\n--- ⏳ 3. VERIFIKASI RECENCY BOOST ---');
  memory.clear();
  const twoDaysAgo = Date.now() - 48 * 60 * 60 * 1000;
  await memory.remember({ content: 'Anggaran pemasaran Q4 adalah 500 Juta Rupiah (Lama)', createdAt: twoDaysAgo });
  await memory.remember({ content: 'Anggaran pemasaran Q4 direvisi menjadi 750 Juta Rupiah (Baru)' });

  console.log('Pencarian anggaran TANPA boost (salience/recency mati):');
  let searchResults = await memory.recall({ query: 'Berapa anggaran pemasaran Q4?', strategy: 'vector', salience: false, recency: false, limit: 2 });
  searchResults.forEach((res, i) => console.log(`  [${i+1}] Jarak: ${res.distance.toFixed(4)} | Isi: "${res.memory.content}"`));

  console.log('\nPencarian anggaran DENGAN recency boost (default):');
  searchResults = await memory.recall({ query: 'Berapa anggaran pemasaran Q4?', strategy: 'vector', limit: 2 });
  searchResults.forEach((res, i) => console.log(`  [${i+1}] Skor: ${(res.score ?? 0).toFixed(4)} | Isi: "${res.memory.content}"`));

  // 4. MEMORY CONSOLIDATION (CLUSTERING)
  console.log('\n--- 🤝 4. VERIFIKASI MEMORY CONSOLIDATION ---');
  memory.clear();
  await memory.remember({ content: 'Adrian menyukai pemrograman TypeScript.' });
  await memory.remember({ content: 'Adrian sangat suka menulis kode dalam bahasa TypeScript.' });
  await memory.remember({ content: 'Hari ini hujan deras di Jakarta.' });

  const emb1 = await provider.embedText('Adrian menyukai pemrograman TypeScript.', 'passage');
  const emb2 = await provider.embedText('Adrian sangat suka menulis kode dalam bahasa TypeScript.', 'passage');
  const dist = cosineDistance(emb1, emb2);
  console.log(`Jarak cosine antara dua memori Adrian: ${dist.toFixed(4)}`);

  const mockSummarizer = async (texts: string[]) => {
    console.log(`- Menerima ${texts.length} memori yang mirip untuk diringkas:`);
    texts.forEach(t => console.log(`    * "${t}"`));
    return 'Adrian adalah programmer TypeScript.';
  };

  // Set threshold slightly larger than actual distance to guarantee clustering
  const stats = await memory.consolidate(mockSummarizer, { threshold: dist + 0.02 });
  console.log(`Hasil konsolidasi: ${JSON.stringify(stats)}`);

  console.log('\nHasil setelah konsolidasi:');
  const allResults = await memory.recall({ query: 'Adrian', limit: 5 });
  allResults.forEach((res, i) => {
    console.log(`  [${i+1}] Skor: ${(res.score ?? 0).toFixed(4)} | Isi: "${res.memory.content}" | Consolidated: ${res.memory.metadata._isConsolidated ? 'YA' : 'TIDAK'}`);
  });

  memory.close();
}

runUltimateDemo().catch(console.error);
