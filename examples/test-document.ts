import { writeFileSync, existsSync, unlinkSync } from 'node:fs';
import * as XLSX from 'xlsx';
import { RMemory, LocalTextEmbeddingProvider } from '../dist/index.js';

// Setup file paths
const txtPath = 'test-doc.txt';
const xlsxPath = 'test-sheet.xlsx';

function createSampleFiles() {
  console.log('Membuat file uji dokumen...');

  // 1. Create a TXT file
  const txtContent = `
R-Memory adalah library TypeScript untuk fungsi memori agen AI.
Library ini menggunakan database vector SQLite untuk menyimpan data secara efisien.
Fitur utamanya meliputi pencarian semantik teks, pencarian gambar (multimodal),
dan dukungan ekstraksi dokumen (PDF, Word, TXT, Excel).
  `.trim();
  writeFileSync(txtPath, txtContent, 'utf-8');
  console.log(`- File TXT dibuat di: ${txtPath}`);

  // 2. Create an Excel (.xlsx) file using SheetJS
  const wsData = [
    ['Nama Agen', 'Keahlian', 'Status Operasional', 'Lokasi'],
    ['Nexus-7', 'Analisis Data & Prediksi', 'Aktif', 'Jakarta'],
    ['Vanguard-1', 'Keamanan Siber & Enkripsi', 'Aktif', 'Surabaya'],
    ['Echo-5', 'Pemrosesan Bahasa Alami', 'Standby', 'Bandung'],
    ['Atlas-9', 'Navigasi & Logistik Otomatis', 'Non-Aktif', 'Medan']
  ];
  const ws = XLSX.utils.aoa_to_sheet(wsData);
  const wb = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(wb, ws, 'Daftar Agen');
  XLSX.writeFile(wb, xlsxPath);
  console.log(`- File Excel dibuat di: ${xlsxPath}`);
}

async function runDemo() {
  createSampleFiles();

  console.log('\nMenginisialisasi RMemory dengan model embeddinggemma-300m...');
  const provider = new LocalTextEmbeddingProvider();
  const memory = new RMemory({
    dbPath: 'document_memories.db',
    collectionName: 'doc_chunks',
    embeddingProvider: provider
  });

  // Dokumen tidak ikut terhapus oleh clear(); bersihkan dokumen demo lama secara eksplisit.
  for (const doc of memory.listDocuments()) memory.deleteDocument(doc.id);
  memory.clear();

  // 1. Ingest TXT Document
  console.log('\nMengimpor dokumen TXT ke document engine...');
  const txtChunks = await memory.addDocument({
    pathOrBuffer: txtPath,
    type: 'txt',
    chunkSize: 150,
    chunkOverlap: 30,
    metadata: { source: 'doc_txt', category: 'manual' }
  });
  console.log(`Dokumen TXT berhasil diimpor menjadi ${txtChunks.length} chunks.`);

  // 2. Ingest Excel Document
  console.log('\nMengimpor dokumen Excel (.xlsx) ke document engine...');
  const xlsxChunks = await memory.addDocument({
    pathOrBuffer: xlsxPath,
    type: 'xlsx',
    chunkSize: 200,
    chunkOverlap: 40,
    metadata: { source: 'doc_xlsx', category: 'operational' }
  });
  console.log(`Dokumen Excel berhasil diimpor menjadi ${xlsxChunks.length} chunks.`);

  // Dokumen dicari lewat searchDocuments(); recall() hanya mencari memori.
  console.log('\n--- 🔎 MENJALANKAN PENCARIAN DOKUMEN ---');

  const showHits = async (query: string) => {
    console.log(`\nQuery: "${query}"`);
    const hits = await memory.searchDocuments(query, { limit: 1 });
    hits.forEach((res, i) => {
      console.log(`  [${i+1}] Skor: ${res.score.toFixed(4)} | Jarak: ${res.distance.toFixed(4)} | Dokumen: "${res.document.title}" | Isi chunk: "${res.chunk.content}"`);
    });
  };

  await showHits('Fitur utama r-memory apa saja?');
  await showHits('Agen yang di Surabaya tugasnya apa?');
  await showHits('Tampilkan status Echo-5');

  // Clean up
  memory.close();
  try {
    if (existsSync(txtPath)) unlinkSync(txtPath);
    if (existsSync(xlsxPath)) unlinkSync(xlsxPath);
    console.log('\nFile uji dokumen sementara berhasil dihapus.');
  } catch (e) {}
}

runDemo().catch(console.error);
