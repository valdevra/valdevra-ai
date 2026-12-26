import { fnv1aHash } from '../contracts/utils';

const DB_NAME = 'valdevra-ai-local-store';
const DB_VERSION = 1;
const STORE_NAME = 'kv';

interface StoredEnvelope<T> {
  value: T;
  checksum: string;
  version: number;
  updatedAt: string;
}

/**
 * Permanent local-only storage adapter.
 * Uses IndexedDB in compatible browsers with localStorage / in-memory fallback
 * so unit tests in Node.js and restricted browser contexts work seamlessly.
 */
export class LocalStorageAdapter {
  private memory = new Map<string, string>();
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private mode: 'indexeddb' | 'localstorage' | 'memory' = 'memory';

  constructor() {
    if (typeof indexedDB !== 'undefined') {
      this.mode = 'indexeddb';
    } else if (typeof localStorage !== 'undefined') {
      this.mode = 'localstorage';
    }
  }

  public getStorageMode(): 'indexeddb' | 'localstorage' | 'memory' {
    return this.mode;
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (typeof indexedDB === 'undefined') return Promise.resolve(null);
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase | null>((resolve) => {
      try {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME);
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => {
          this.mode = typeof localStorage !== 'undefined' ? 'localstorage' : 'memory';
          resolve(null);
        };
      } catch {
        this.mode = typeof localStorage !== 'undefined' ? 'localstorage' : 'memory';
        resolve(null);
      }
    });
    return this.dbPromise;
  }

  public async set<T>(key: string, value: T, version = 1): Promise<string> {
    const serializedValue = JSON.stringify(value);
    const checksum = fnv1aHash(serializedValue);
    const envelope: StoredEnvelope<T> = {
      value,
      checksum,
      version,
      updatedAt: new Date().toISOString(),
    };
    const raw = JSON.stringify(envelope);
    this.memory.set(key, raw);

    const db = await this.openDb();
    if (db) {
      await new Promise<void>((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, 'readwrite');
          tx.objectStore(STORE_NAME).put(raw, key);
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch {
          resolve();
        }
      });
    } else if (typeof localStorage !== 'undefined') {
      try {
        localStorage.setItem(`valdevra:${key}`, raw);
      } catch {
        // Quota exceeded or restricted storage — retained in memory
      }
    }
    return checksum;
  }

  public async get<T>(key: string): Promise<{ value: T; checksum: string; valid: boolean } | null> {
    let raw: string | null = this.memory.get(key) ?? null;

    if (!raw) {
      const db = await this.openDb();
      if (db) {
        raw = await new Promise<string | null>((resolve) => {
          try {
            const tx = db.transaction(STORE_NAME, 'readonly');
            const req = tx.objectStore(STORE_NAME).get(key);
            req.onsuccess = () => resolve(typeof req.result === 'string' ? req.result : null);
            req.onerror = () => resolve(null);
          } catch {
            resolve(null);
          }
        });
      } else if (typeof localStorage !== 'undefined') {
        try {
          raw = localStorage.getItem(`valdevra:${key}`);
        } catch {
          raw = null;
        }
      }
    }

    if (!raw) return null;
    try {
      const env = JSON.parse(raw) as StoredEnvelope<T>;
      const actualHash = fnv1aHash(JSON.stringify(env.value));
      return { value: env.value, checksum: env.checksum, valid: actualHash === env.checksum };
    } catch {
      return null;
    }
  }

  public async remove(key: string): Promise<void> {
    this.memory.delete(key);
    const db = await this.openDb();
    if (db) {
      await new Promise<void>((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, 'readwrite');
          tx.objectStore(STORE_NAME).delete(key);
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch {
          resolve();
        }
      });
    }
    if (typeof localStorage !== 'undefined') {
      try {
        localStorage.removeItem(`valdevra:${key}`);
      } catch {
        // ignore
      }
    }
  }

  public async clearAll(): Promise<void> {
    this.memory.clear();
    const db = await this.openDb();
    if (db) {
      await new Promise<void>((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, 'readwrite');
          tx.objectStore(STORE_NAME).clear();
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch {
          resolve();
        }
      });
    }
    if (typeof localStorage !== 'undefined') {
      try {
        const keys: string[] = [];
        for (let i = 0; i < localStorage.length; i++) {
          const k = localStorage.key(i);
          if (k?.startsWith('valdevra:')) keys.push(k);
        }
        keys.forEach((k) => localStorage.removeItem(k));
      } catch {
        // ignore
      }
    }
  }

  public async verifyIntegrity(keys: string[]): Promise<Array<{ key: string; status: 'ok' | 'missing' | 'corrupt'; checksum?: string }>> {
    const out: Array<{ key: string; status: 'ok' | 'missing' | 'corrupt'; checksum?: string }> = [];
    for (const key of keys) {
      const record = await this.get<unknown>(key);
      if (!record) out.push({ key, status: 'missing' });
      else if (!record.valid) out.push({ key, status: 'corrupt', checksum: record.checksum });
      else out.push({ key, status: 'ok', checksum: record.checksum });
    }
    return out;
  }
}
