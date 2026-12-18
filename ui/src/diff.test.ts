import { describe, expect, it } from 'vitest';
import { diffWords } from './diff';

const join = (kind: string, parts: ReturnType<typeof diffWords>) => parts.filter((p) => p.kind === kind).map((p) => p.text.trim()).join('|');

describe('diffWords', () => {
  it('marks the changed value only', () => {
    const parts = diffWords('The meeting is at 2:00 in EB 32C2', 'The meeting is at 3:30 in EB 32C2');
    expect(join('del', parts)).toBe('2:00');
    expect(join('add', parts)).toBe('3:30');
    expect(parts.map((p) => p.text).join('').length).toBeGreaterThan(0);
  });

  it('rebuilds both texts', () => {
    const a = 'reserve is $10 million as agreed';
    const b = 'reserve is now $12 million';
    const parts = diffWords(a, b);
    expect(parts.filter((p) => p.kind !== 'add').map((p) => p.text).join('')).toBe(a);
    expect(parts.filter((p) => p.kind !== 'del').map((p) => p.text).join('')).toBe(b);
  });
});
