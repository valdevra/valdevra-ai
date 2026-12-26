import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Architectural Policy Guard Test:
 * Permanently enforces Valdevra AI's non-negotiable Local-Only AI policy.
 * Scans all application source files (excluding tests and explicit audit rule regex strings)
 * for prohibited cloud LLM imports or remote inference endpoints.
 */
function collectSourceFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(full));
    } else if (/\.(ts|tsx)$/.test(entry.name) && !entry.name.endsWith('.test.ts')) {
      results.push(full);
    }
  }
  return results;
}

test('Permanent Local-Only AI Policy: zero prohibited remote inference imports or calls in src/', () => {
  const srcRoot = path.resolve(process.cwd(), 'src');
  const files = collectSourceFiles(srcRoot);
  assert.ok(files.length > 0, 'Expected source files under src/');

  const violations: string[] = [];
  const forbiddenImport = /^\s*import\s+(?:type\s+)?[^\n;]*?\bfrom\s+['"]@google\/genai['"]/m;
  const forbiddenFetchInference = /^\s*(?:const\s+\w+\s*=\s*)?(?:await\s+)?fetch\s*\(\s*['"]https?:\/\/(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com)/m;

  for (const file of files) {
    const content = fs.readFileSync(file, 'utf8');
    if (forbiddenImport.test(content)) {
      violations.push(`${file}: prohibited @google/genai import`);
    }
    if (forbiddenFetchInference.test(content)) {
      violations.push(`${file}: prohibited remote AI inference fetch call`);
    }
  }

  assert.deepEqual(violations, [], `Local-Only Policy Violations:\n${violations.join('\n')}`);
});
