/** L2-normalize a vector in place-copy; zero vectors are returned unchanged. */
export function normalizeVector(vector: ArrayLike<number>): number[] {
  let sumSq = 0;
  for (let i = 0; i < vector.length; i++) sumSq += vector[i] * vector[i];
  const magnitude = Math.sqrt(sumSq);
  if (magnitude === 0) return Array.from(vector);
  const out = new Array<number>(vector.length);
  for (let i = 0; i < vector.length; i++) out[i] = vector[i] / magnitude;
  return out;
}

/**
 * Splits a flat batch embedding buffer into per-text vectors.
 * Throws when the buffer size does not match count × dimensions, so a
 * model whose output size differs from the provider declaration fails
 * loudly instead of corrupting stored vectors.
 */
export function splitBatchEmbeddings(data: Float32Array, dimensions: number, count: number): number[][] {
  const expected = dimensions * count;
  if (data.length !== expected) {
    throw new Error(
      `Embedding model returned ${data.length} values for ${count} text(s); expected ${expected} (${dimensions} dimensions each). ` +
      'The configured model dimensions do not match this provider.'
    );
  }
  const results: number[][] = new Array(count);
  for (let i = 0; i < count; i++) {
    results[i] = Array.from(data.subarray(i * dimensions, (i + 1) * dimensions));
  }
  return results;
}

export function assertFiniteVector(vector: ArrayLike<number>, context: string): void {
  for (let i = 0; i < vector.length; i++) {
    if (!Number.isFinite(vector[i])) {
      throw new Error(`Embedding provider returned a non-finite value at index ${i} (${context})`);
    }
  }
}
