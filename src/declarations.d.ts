declare module 'pdf-parse' {
  interface PDFParseResult {
    numpages: number;
    numrender: number;
    info: unknown;
    metadata: unknown;
    text: string;
    version: string;
  }

  function pdf(dataBuffer: Buffer, options?: Record<string, unknown>): Promise<PDFParseResult>;
  export default pdf;
}

declare module 'mammoth' {
  interface MammothResult {
    value: string;
    messages: unknown[];
  }

  export function extractRawText(options: { buffer: Buffer }): Promise<MammothResult>;
}

declare module 'bun:sqlite' {
  export const Database: unknown;
}

declare module 'better-sqlite3' {
  const Database: unknown;
  export default Database;
}
