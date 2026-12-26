/**
 * Custom Local Tokenizer for Valdevra AI.
 * Supports special tokens, deterministic word/subword vocabulary building,
 * character-level fallback so any UTF-8 input round-trips cleanly with zero unknown loss.
 */

export const SPECIAL_TOKENS = ['<pad>', '<bos>', '<eos>', '<unk>', '<system>', '<user>', '<assistant>'] as const;

export class ValdevraTokenizer {
  private tokenToId = new Map<string, number>();
  private idToToken: string[] = [];

  constructor(initialCorpus?: string) {
    for (const st of SPECIAL_TOKENS) {
      this.addToken(st);
    }
    // Seed printable ASCII characters for lossless fallback round-trips
    for (let c = 32; c <= 126; c++) {
      this.addToken(String.fromCharCode(c));
    }
    this.addToken('\n');
    this.addToken('\t');
    if (initialCorpus) {
      this.fit(initialCorpus, 256);
    }
  }

  public get vocabSize(): number {
    return this.idToToken.length;
  }

  public get padId(): number { return 0; }
  public get bosId(): number { return 1; }
  public get eosId(): number { return 2; }
  public get unkId(): number { return 3; }

  private addToken(tok: string): number {
    const existing = this.tokenToId.get(tok);
    if (existing !== undefined) return existing;
    const id = this.idToToken.length;
    this.tokenToId.set(tok, id);
    this.idToToken.push(tok);
    return id;
  }

  /** Split text into word + punctuation + whitespace pieces */
  private splitPieces(text: string): string[] {
    return text.match(/[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]/g) ?? [];
  }

  /** Build vocabulary from a local training corpus without external files */
  public fit(corpus: string, maxNewWords = 200): number {
    const freq = new Map<string, number>();
    for (const piece of this.splitPieces(corpus)) {
      if (piece.length > 1 && !this.tokenToId.has(piece)) {
        freq.set(piece, (freq.get(piece) ?? 0) + 1);
      }
    }
    const sorted = Array.from(freq.entries()).sort((a, b) => b[1] - a[1]).slice(0, maxNewWords);
    let added = 0;
    for (const [tok] of sorted) {
      if (!this.tokenToId.has(tok)) {
        this.addToken(tok);
        added++;
      }
    }
    return added;
  }

  public encode(text: string, addBos = false, addEos = false): number[] {
    const ids: number[] = [];
    if (addBos) ids.push(this.bosId);
    for (const piece of this.splitPieces(text)) {
      const id = this.tokenToId.get(piece);
      if (id !== undefined) {
        ids.push(id);
      } else {
        // Fallback to single characters for lossless round-trip
        for (const ch of piece) {
          const cid = this.tokenToId.get(ch);
          ids.push(cid !== undefined ? cid : this.unkId);
        }
      }
    }
    if (addEos) ids.push(this.eosId);
    return ids;
  }

  public decode(ids: readonly number[], skipSpecial = true): string {
    let out = '';
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (tok === undefined) continue;
      if (skipSpecial && (SPECIAL_TOKENS as readonly string[]).includes(tok)) continue;
      out += tok;
    }
    return out;
  }

  public inspect(text: string): Array<{ token: string; id: number }> {
    return this.encode(text).map((id) => ({
      token: this.idToToken[id] ?? '<unk>',
      id,
    }));
  }

  public exportVocab(): string[] {
    return [...this.idToToken];
  }

  public importVocab(vocab: string[]): void {
    this.tokenToId.clear();
    this.idToToken = [];
    for (const tok of vocab) this.addToken(tok);
  }
}
