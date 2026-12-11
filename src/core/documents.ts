/**
 * Document text extraction and chunking.
 *
 * Parser libraries (pdf-parse, mammoth, xlsx) are imported lazily inside
 * each extractor so consumers that only use text memories never load them.
 */

export type DocumentTextType = 'pdf' | 'docx' | 'xlsx' | 'txt';

export async function extractTextFromPDF(buffer: Buffer): Promise<string> {
  const { default: pdf } = await import('pdf-parse');
  const data = await pdf(buffer);
  return data.text || '';
}

export async function extractTextFromDocx(buffer: Buffer): Promise<string> {
  const mammoth = await import('mammoth');
  const result = await mammoth.extractRawText({ buffer });
  return result.value || '';
}

export async function extractTextFromXlsx(buffer: Buffer): Promise<string> {
  const XLSX = await import('xlsx');
  const workbook = XLSX.read(buffer, { type: 'buffer' });
  let text = '';
  for (const sheetName of workbook.SheetNames) {
    const sheet = workbook.Sheets[sheetName];
    const csv = XLSX.utils.sheet_to_csv(sheet);
    if (csv.trim()) {
      text += `Sheet: ${sheetName}\n${csv}\n`;
    }
  }
  return text;
}

/** Extracts plain text from a document buffer by declared type. */
export async function extractTextFromBuffer(buffer: Buffer, type: DocumentTextType): Promise<string> {
  switch (type) {
    case 'pdf':
      return extractTextFromPDF(buffer);
    case 'docx':
      return extractTextFromDocx(buffer);
    case 'xlsx':
      return extractTextFromXlsx(buffer);
    case 'txt':
      return buffer.toString('utf-8');
    default:
      throw new Error(`Unsupported document type: ${type satisfies never}`);
  }
}

function assertChunkParams(chunkSize: number, chunkOverlap: number): void {
  if (!Number.isSafeInteger(chunkSize) || chunkSize <= 0) {
    throw new RangeError('chunkSize must be a positive integer');
  }
  if (!Number.isSafeInteger(chunkOverlap) || chunkOverlap < 0 || chunkOverlap >= chunkSize) {
    throw new RangeError('chunkOverlap must be an integer with 0 <= chunkOverlap < chunkSize');
  }
}

/**
 * Splits text into chunks with a sliding window and word-boundary alignment.
 *
 * Whitespace runs are collapsed to single spaces but newlines are kept, so
 * structured text (CSV rows, lists, code) retains its line structure.
 * The window advances by at least half of chunkSize per step, which keeps
 * termination guaranteed even when the overlap is close to chunkSize and
 * word-boundary trimming shortens a chunk below the overlap.
 */
export function chunkText(text: string, chunkSize = 500, chunkOverlap = 100): string[] {
  assertChunkParams(chunkSize, chunkOverlap);

  const normalized = text.replace(/\r\n?/g, '\n').replace(/[ \t]+/g, ' ');
  const minStep = Math.max(1, Math.floor(chunkSize / 2));
  const chunks: string[] = [];

  let start = 0;
  while (start < normalized.length) {
    let end = Math.min(start + chunkSize, normalized.length);

    if (end < normalized.length) {
      const lastSpace = normalized.lastIndexOf(' ', end - 1);
      const lastNewline = normalized.lastIndexOf('\n', end - 1);
      const boundary = Math.max(lastSpace, lastNewline);
      if (boundary > start + chunkSize * 0.8) {
        end = boundary;
      }
    }

    const trimmed = normalized.slice(start, end).trim();
    if (trimmed) chunks.push(trimmed);

    if (end >= normalized.length) break;
    start = Math.max(end - chunkOverlap, start + minStep);
  }

  return chunks;
}

export interface ParentChildChunks {
  parentText: string;
  childChunks: string[];
}

/** Splits text hierarchically into parent chunks and smaller child chunks. */
export function chunkTextParentChild(
  text: string,
  parentSize = 1000,
  parentOverlap = 200,
  childSize = 200,
  childOverlap = 50
): ParentChildChunks[] {
  assertChunkParams(parentSize, parentOverlap);
  assertChunkParams(childSize, childOverlap);
  return chunkText(text, parentSize, parentOverlap).map((parentText) => ({
    parentText,
    childChunks: chunkText(parentText, childSize, childOverlap),
  }));
}
