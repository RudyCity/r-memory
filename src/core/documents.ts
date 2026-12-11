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

export interface DetailedChunk {
  text: string;
  /** Character offset of `text` in the (CRLF-normalized) source. */
  start: number;
  /** Exclusive end offset in the source. */
  end: number;
  /** Markdown heading governing this chunk, or null outside any heading. */
  heading: string | null;
}

export interface MarkdownSection {
  heading: string | null;
  /** Offset of the section (its heading line, or 0 for the preamble). */
  start: number;
  /** Offset where the section body begins (after the heading line). */
  contentStart: number;
  /** Exclusive end offset of the section. */
  end: number;
}

/**
 * Splits text into markdown sections at headings: ATX (`#` … `######`) and
 * setext (a text line underlined by `===` or `---`). Returns one preamble
 * section (heading null) when text precedes the first heading, or a single
 * null-heading section when there are no headings. A `---` line only counts
 * as setext when the previous line is plain text (not blank/list/heading),
 * so thematic breaks and YAML fences are not mistaken for headings.
 */
export function splitMarkdownSections(text: string): MarkdownSection[] {
  const normalized = text.replace(/\r\n?/g, '\n');
  interface LineInfo { start: number; end: number; nextStart: number; text: string }
  const lines: LineInfo[] = [];
  let cursor = 0;
  while (cursor <= normalized.length) {
    const newlineAt = normalized.indexOf('\n', cursor);
    const end = newlineAt >= 0 ? newlineAt : normalized.length;
    lines.push({ start: cursor, end, nextStart: newlineAt >= 0 ? newlineAt + 1 : normalized.length, text: normalized.slice(cursor, end) });
    if (newlineAt < 0) break;
    cursor = newlineAt + 1;
    if (cursor >= normalized.length) break;
  }

  const headings: Array<{ heading: string; start: number; contentStart: number }> = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const atx = line.text.match(/^#{1,6}\s+(.*\S)\s*$/);
    if (atx) {
      headings.push({ heading: atx[1].trim(), start: line.start, contentStart: line.nextStart });
      continue;
    }
    // Setext underline: previous line is plain text, this line is === or ---.
    if (/^=+\s*$/.test(line.text) || /^-+\s*$/.test(line.text)) {
      const prev = lines[i - 1];
      if (
        prev &&
        prev.text.trim().length > 0 &&
        !/^#{1,6}\s/.test(prev.text) &&
        !/^\s*([-*+]\s|\d+[.)]\s)/.test(prev.text) &&
        !/^=+\s*$/.test(prev.text) &&
        !(/^-+\s*$/.test(prev.text) && i < 2) // leading --- is a fence, not a heading (no prev handled above)
      ) {
        // Avoid double-counting: skip if this prev line already became a heading.
        if (!headings.some((h) => h.start === prev.start)) {
          headings.push({ heading: prev.text.trim(), start: prev.start, contentStart: line.nextStart });
        }
      }
    }
  }

  if (headings.length === 0) {
    return [{ heading: null, start: 0, contentStart: 0, end: normalized.length }];
  }
  headings.sort((a, b) => a.start - b.start);
  const sections: MarkdownSection[] = [];
  if (headings[0].start > 0) {
    sections.push({ heading: null, start: 0, contentStart: 0, end: headings[0].start });
  }
  headings.forEach((entry, i) => {
    sections.push({
      heading: entry.heading,
      start: entry.start,
      contentStart: entry.contentStart,
      end: i + 1 < headings.length ? headings[i + 1].start : normalized.length,
    });
  });
  return sections;
}

function chunkSectionDetailed(
  normalized: string,
  section: MarkdownSection,
  chunkSize: number,
  chunkOverlap: number,
): DetailedChunk[] {
  const body = normalized.slice(section.contentStart, section.end);
  const baseOffset = section.contentStart;
  const minStep = Math.max(1, Math.floor(chunkSize / 2));
  const chunks: DetailedChunk[] = [];
  let start = 0;
  while (start < body.length) {
    let end = Math.min(start + chunkSize, body.length);
    if (end < body.length) {
      const lastSpace = body.lastIndexOf(' ', end - 1);
      const lastNewline = body.lastIndexOf('\n', end - 1);
      const boundary = Math.max(lastSpace, lastNewline);
      if (boundary > start + chunkSize * 0.8) end = boundary;
    }
    const slice = body.slice(start, end);
    const leading = slice.length - slice.trimStart().length;
    const trailing = slice.length - slice.trimEnd().length;
    const trimmed = slice.trim();
    if (trimmed) {
      chunks.push({
        text: trimmed,
        start: baseOffset + start + leading,
        end: baseOffset + end - trailing,
        heading: section.heading,
      });
    }
    if (end >= body.length) break;
    start = Math.max(end - chunkOverlap, start + minStep);
  }
  return chunks;
}

/**
 * Heading-aware chunking with exact source offsets. Each chunk carries the
 * markdown heading governing its section plus `start`/`end` character
 * offsets into the CRLF-normalized source text.
 */
export function chunkTextDetailed(text: string, chunkSize = 500, chunkOverlap = 100): DetailedChunk[] {
  assertChunkParams(chunkSize, chunkOverlap);
  const normalized = text.replace(/\r\n?/g, '\n');
  const out: DetailedChunk[] = [];
  for (const section of splitMarkdownSections(normalized)) {
    out.push(...chunkSectionDetailed(normalized, section, chunkSize, chunkOverlap));
  }
  return out;
}

/** Source-code file extensions routed to declaration-aware chunking. */
export const CODE_FILE_EXTENSIONS = new Set([
  '.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs', '.py', '.rs', '.go',
  '.java', '.kt', '.scala', '.c', '.h', '.cpp', '.hpp', '.cc', '.cs',
  '.rb', '.php', '.swift', '.m', '.mm', '.lua', '.sh', '.bash', '.zsh',
  '.ps1', '.sql', '.vue', '.svelte',
]);

const DECLARATION_RE =
  /^\s{0,4}(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?(?:function\s*\*?\s*[\w$]+|class\s+[\w$]+|interface\s+[\w$]+|type\s+[\w$]+\s*=|const\s+[\w$]+\s*=|let\s+[\w$]+\s*=|var\s+[\w$]+\s*=|enum\s+[\w$]+|def\s+\w+|fn\s+\w+|func\s+\w+|impl\b|pub\s+(?:fn|struct|enum|trait|impl|mod)\b|struct\s+\w+|trait\s+\w+|mod\s+\w+|package\s+\w+|module\s+\w+)/;

/**
 * Declaration-aware code chunking (the text-mode analogue of heading
 * splitting): segments start at top-level function/class/def/fn/func
 * style declarations, tiny segments merge into the previous chunk up
 * to `chunkSize`, and oversized segments fall back to offset-window
 * chunking. Each chunk's `heading` is its governing declaration
 * signature (trimmed), offsets are exact into the normalized source.
 */
export function chunkCodeDetailed(text: string, chunkSize = 500, chunkOverlap = 100): DetailedChunk[] {
  assertChunkParams(chunkSize, chunkOverlap);
  const normalized = text.replace(/\r\n?/g, '\n');
  interface Seg { heading: string | null; start: number; end: number }
  const segments: Seg[] = [];
  let cursor = 0;
  let current: Seg = { heading: null, start: 0, end: normalized.length };
  const flush = (end: number): void => {
    current.end = end;
    if (normalized.slice(current.start, end).trim()) segments.push(current);
  };
  while (cursor < normalized.length) {
    const newlineAt = normalized.indexOf('\n', cursor);
    const lineEnd = newlineAt >= 0 ? newlineAt : normalized.length;
    const line = normalized.slice(cursor, lineEnd);
    if (DECLARATION_RE.test(line)) {
      flush(cursor);
      current = { heading: line.trim().slice(0, 80), start: cursor, end: normalized.length };
    }
    if (newlineAt < 0) break;
    cursor = newlineAt + 1;
  }
  flush(normalized.length);
  if (segments.length === 0) return [];

  const out: DetailedChunk[] = [];
  for (const seg of segments) {
    const segText = normalized.slice(seg.start, seg.end);
    const trimmedLen = segText.trim().length;
    const prev = out[out.length - 1];
    if (prev && trimmedLen > 0 && trimmedLen + (prev.end - prev.start) <= chunkSize) {
      // Merge tiny segments into the previous chunk (keeps offsets exact).
      const merged = normalized.slice(prev.start, seg.end);
      const leading = merged.length - merged.trimStart().length;
      const trailing = merged.length - merged.trimEnd().length;
      prev.text = merged.trim();
      prev.start = prev.start + leading;
      prev.end = seg.end - trailing;
      continue;
    }
    if (trimmedLen <= chunkSize) {
      const leading = segText.length - segText.trimStart().length;
      const trailing = segText.length - segText.trimEnd().length;
      out.push({ text: segText.trim(), start: seg.start + leading, end: seg.end - trailing, heading: seg.heading });
    } else {
      out.push(...chunkSectionDetailed(normalized, { heading: seg.heading, start: seg.start, contentStart: seg.start, end: seg.end }, chunkSize, chunkOverlap));
    }
  }
  return out;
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

export interface DetailedParentChildChunks {
  parent: DetailedChunk;
  children: DetailedChunk[];
}

/**
 * Heading-aware parent-child chunking. Child offsets are shifted into the
 * original source; a child without its own sub-heading inherits the
 * parent's heading.
 */
export function chunkTextParentChildDetailed(
  text: string,
  parentSize = 1000,
  parentOverlap = 200,
  childSize = 200,
  childOverlap = 50,
): DetailedParentChildChunks[] {
  assertChunkParams(parentSize, parentOverlap);
  assertChunkParams(childSize, childOverlap);
  return chunkTextDetailed(text, parentSize, parentOverlap).map((parent) => {
    const children = chunkTextDetailed(parent.text, childSize, childOverlap).map((child) => ({
      text: child.text,
      start: child.start + parent.start,
      end: child.end + parent.start,
      heading: child.heading ?? parent.heading,
    }));
    return { parent, children };
  });
}
