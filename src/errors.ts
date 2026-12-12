/**
 * Failure taxonomy for the memory engine.
 *
 * Two policy refusals have dedicated classes (secret detected, rejected
 * value). Everything new derives from `MemoryError` with a stable `code`;
 * historical validation keeps `TypeError` / `RangeError` shapes callers
 * already handle (both classify as `VALIDATION` via `errorCodeOf`).
 */

export type MemoryErrorCode =
  | 'SECRET_DETECTED'
  | 'REJECTED_VALUE'
  | 'VALIDATION'
  | 'NOT_FOUND'
  | 'READ_ONLY'
  | 'CONFLICT'
  | 'QUOTA_EXCEEDED'
  | 'TENANT_SUSPENDED'
  | 'INTERNAL';

/** Base class for engine failures carrying a stable machine-readable code. */
export class MemoryError extends Error {
  readonly code: MemoryErrorCode;

  constructor(code: MemoryErrorCode, message: string) {
    super(message);
    this.name = new.target.name;
    this.code = code;
  }
}

/** Thrown by write verbs when the engine was opened read-only. */
export class ReadOnlyError extends MemoryError {
  constructor(operation = 'write') {
    super('READ_ONLY', `RMemory was opened read-only; cannot ${operation}`);
  }
}

/** Thrown when a named entity (room, document, skill) does not exist. */
export class NotFoundError extends MemoryError {
  constructor(entity: string, id: string) {
    super('NOT_FOUND', `${entity} not found: ${id}`);
  }
}

/** Thrown by delta sync in `error` conflict mode when local and incoming versions diverge. */
export class SyncConflictError extends MemoryError {
  readonly memoryId: string;
  constructor(memoryId: string) {
    super('CONFLICT', `Sync conflict on memory ${memoryId}: local and incoming versions diverge`);
    this.memoryId = memoryId;
  }
}

/** Thrown when a tenant write would exceed the tenant's memory quota. */
export class QuotaExceededError extends MemoryError {
  readonly tenantSlug: string;
  readonly quota: number;
  constructor(tenantSlug: string, quota: number) {
    super('QUOTA_EXCEEDED', `Tenant '${tenantSlug}' memory quota exceeded (max ${quota})`);
    this.tenantSlug = tenantSlug;
    this.quota = quota;
  }
}

/** Thrown when accessing a suspended tenant through the tenant manager. */
export class TenantSuspendedError extends MemoryError {
  readonly tenantSlug: string;
  constructor(tenantSlug: string) {
    super('TENANT_SUSPENDED', `Tenant '${tenantSlug}' is suspended`);
    this.tenantSlug = tenantSlug;
  }
}

/** Classifies any thrown value into the engine taxonomy. */
export function errorCodeOf(error: unknown): MemoryErrorCode {
  if (error instanceof MemoryError) return error.code;
  if (error instanceof SecretDetectedError) return 'SECRET_DETECTED';
  if (error instanceof RejectedValueError) return 'REJECTED_VALUE';
  if (error instanceof TypeError || error instanceof RangeError) return 'VALIDATION';
  return 'INTERNAL';
}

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
