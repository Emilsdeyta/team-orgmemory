import { describe, expect, it } from 'vitest';
import { STRINGS, translate } from './i18n';

describe('i18n', () => {
  it('has every key in both languages and no empty string', () => {
    const az = Object.keys(STRINGS.az).sort();
    expect(Object.keys(STRINGS.en).sort()).toEqual(az);
    for (const lang of ['az', 'en'] as const) for (const k of az) expect(STRINGS[lang][k as keyof typeof STRINGS.az]).not.toBe('');
  });

  it('uses the same placeholders in both languages', () => {
    const vars = (s: string) => (s.match(/\{\w+\}/g) ?? []).sort().join();
    for (const k of Object.keys(STRINGS.az) as (keyof typeof STRINGS.az)[]) expect(vars(STRINGS.en[k])).toBe(vars(STRINGS.az[k]));
  });

  it('fills placeholders', () => {
    expect(translate('en', 'access.found', { n: 3 })).toBe('Versions found: 3');
  });
});
