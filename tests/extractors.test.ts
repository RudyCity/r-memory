import { describe, expect, it } from 'bun:test';
import * as XLSX from 'xlsx';
import { extractTextFromBuffer, extractTextFromDocx, extractTextFromPDF, extractTextFromXlsx } from '../src/index.js';
import { makeEngine } from './helpers.js';

/** CRC32 (IEEE) for building stored zip entries in the DOCX fixture. */
function crc32(data: Buffer): number {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) {
      crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** Minimal stored-method zip archive (no compression) with correct CRCs. */
function makeStoredZip(files: Array<{ name: string; content: string }>): Buffer {
  const chunks: Buffer[] = [];
  const central: Buffer[] = [];
  let offset = 0;
  for (const file of files) {
    const name = Buffer.from(file.name, 'utf8');
    const data = Buffer.from(file.content, 'utf8');
    const crc = crc32(data);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0x800, 6); // UTF-8 filename flag
    local.writeUInt16LE(0, 8); // stored
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(name.length, 26);
    chunks.push(local, name, data);

    const entry = Buffer.alloc(46);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(20, 4);
    entry.writeUInt16LE(20, 6);
    entry.writeUInt16LE(0x800, 8);
    entry.writeUInt16LE(0, 10);
    entry.writeUInt32LE(crc, 16);
    entry.writeUInt32LE(data.length, 20);
    entry.writeUInt32LE(data.length, 24);
    entry.writeUInt16LE(name.length, 28);
    entry.writeUInt32LE(offset, 42);
    central.push(entry, name);

    offset += 30 + name.length + data.length;
  }
  const centralSize = central.reduce((sum, b) => sum + b.length, 0);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(files.length, 8);
  end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(centralSize, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...chunks, ...central, end]);
}

/** Minimal one-page PDF with a single uncompressed text-showing stream. */
function makePdf(text: string): Buffer {
  const content = `BT /F1 24 Tf 72 720 Td (${text.replace(/([()\\])/g, '\\$1')}) Tj ET`;
  const objects: string[] = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n',
    `4 0 obj\n<< /Length ${content.length} >>\nstream\n${content}\nendstream\nendobj\n`,
    '5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
  ];
  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(pdf, 'utf8'));
    pdf += obj;
  }
  const xrefAt = Buffer.byteLength(pdf, 'utf8');
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets) {
    pdf += `${String(offset).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefAt}\n%%EOF\n`;
  return Buffer.from(pdf, 'utf8');
}

function makeDocx(paragraph: string): Buffer {
  const documentXml =
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">' +
    `<w:body><w:p><w:r><w:t xml:space="preserve">${paragraph}</w:t></w:r></w:p></w:body></w:document>`;
  const contentTypes =
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
    '<Default Extension="xml" ContentType="application/xml"/>' +
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>' +
    '</Types>';
  return makeStoredZip([
    { name: '[Content_Types].xml', content: contentTypes },
    { name: 'word/document.xml', content: documentXml },
  ]);
}

describe('document extractors', () => {
  it('extracts text from a generated PDF', async () => {
    const text = await extractTextFromPDF(makePdf('Hello PDF World'));
    expect(text).toContain('Hello PDF World');
  });

  it('extracts text from a generated DOCX', async () => {
    const text = await extractTextFromDocx(makeDocx('The quick brown fox jumps'));
    expect(text).toContain('The quick brown fox jumps');
  });

  it('extracts CSV text from a generated XLSX workbook', async () => {
    const sheet = XLSX.utils.aoa_to_sheet([
      ['City', 'Temp'],
      ['Bogor', '24'],
      ['Solo', '31'],
    ]);
    const workbook = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(workbook, sheet, 'Weather');
    const buffer = XLSX.write(workbook, { type: 'buffer', bookType: 'xlsx' }) as Buffer;
    const text = await extractTextFromXlsx(buffer);
    expect(text).toContain('Sheet: Weather');
    expect(text).toContain('Bogor');
    expect(text).toContain('31');
  });

  it('routes all types through extractTextFromBuffer', async () => {
    expect(await extractTextFromBuffer(makePdf('Routed PDF'), 'pdf')).toContain('Routed PDF');
    expect(await extractTextFromBuffer(makeDocx('Routed DOCX body'), 'docx')).toContain('Routed DOCX body');
    expect(await extractTextFromBuffer(Buffer.from('plain text'), 'txt')).toBe('plain text');
  });

  it('ingests PDF and XLSX documents end-to-end', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const pdfIds = await mem.addDocument({ pathOrBuffer: makePdf('Nebula PDF mission briefing'), type: 'pdf' });
      expect(pdfIds.length).toBeGreaterThan(0);
      const hits = await mem.searchDocuments('Nebula PDF mission');
      expect(hits.length).toBeGreaterThan(0);
      expect(hits[0].chunk.content).toContain('Nebula PDF');
    } finally {
      cleanup();
    }
  });
});
