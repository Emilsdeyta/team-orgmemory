import { describe, expect, it } from 'vitest';
import { withLens } from './conversations';

describe('withLens', () => {
  it('prefixes the date the planner reads', () => {
    expect(withLens('what is the budget?', '2001-05-03')).toBe('As of 3 May 2001, what is the budget?');
  });
  it('leaves the question alone without a lens', () => {
    expect(withLens('what is the budget?', null)).toBe('what is the budget?');
    expect(withLens('q', 'bad')).toBe('q');
  });
});
