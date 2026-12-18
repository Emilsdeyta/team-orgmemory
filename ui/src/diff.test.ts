import { describe, expect, it } from 'vitest';
import { changedShare, diffWords, isSalient } from './diff';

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

describe('changedShare and isSalient', () => {
  it('is low for a one-value change and high for a rewrite', () => {
    expect(changedShare(diffWords('The meeting is at 2:00 in EB 32C2', 'The meeting is at 3:30 in EB 32C2'))).toBeLessThan(0.3);
    expect(changedShare(diffWords('The board approved $2M for phase 1', 'Budget reduced to $1.5M and moved to September'))).toBeGreaterThan(0.5);
  });
  it('spots values, months and change verbs', () => {
    expect(isSalient('$1.5M')).toBe(true);
    expect(isSalient('September.')).toBe(true);
    expect(isSalient('postponed')).toBe(true);
    expect(isSalient('the')).toBe(false);
  });
});
