/**
 * Failure types raised by the memory engine on its two policy refusals:
 * writing a secret in strict privacy mode, and writing a value that was
 * previously forgotten as wrong (tombstoned). All other validation keeps
 * the historical `TypeError` / `RangeError` shapes callers already handle.
 */

/** Thrown when `remember`/`update` is given secret-looking content while privacy mode is `strict`. */
export class SecretDetectedError extends Error {
  readonly code = 'SECRET_DETECTED';
  readonly kinds: string[];

  constructor(kinds: string[]) {
    super(`Secret detected (${kinds.join(', ')}); refusing to store`);
    this.name = 'SecretDetectedError';
    this.kinds = [...kinds];
  }
}

/** Thrown when writing content that matches a tombstone (previously forgotten as wrong). */
export class RejectedValueError extends Error {
  readonly code = 'REJECTED_VALUE';
  readonly reason: string | null;

  constructor(reason: string | null) {
    super('Value was previously forgotten as wrong and is rejected');
    this.name = 'RejectedValueError';
    this.reason = reason;
  }
}
