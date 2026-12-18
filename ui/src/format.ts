import type { Lang } from './i18n';

const MONTHS: Record<Lang, string[]> = {
  az: ['yanvar', 'fevral', 'mart', 'aprel', 'may', 'iyun', 'iyul', 'avqust', 'sentyabr', 'oktyabr', 'noyabr', 'dekabr'],
  en: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
};

/** "2001-05-03" or an ISO time → "3 May 2001" / "3 may 2001"; the calendar day is read as written. */
export function formatDate(iso: string | null | undefined, lang: Lang): string {
  if (!iso) return '—';
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  if (!m) return iso;
  const [, y, mo, d] = m;
  return `${Number(d)} ${MONTHS[lang][Number(mo) - 1]} ${y}`;
}

export const sameDay = (a: string, b: string) => a.slice(0, 10) === b.slice(0, 10);

export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)} s`;
}

/** "jeff.dasovich@enron.com" → "jeff.dasovich"; the full address stays available as a tooltip. */
export function senderName(sender: string): string {
  const at = sender.indexOf('@');
  return at > 0 ? sender.slice(0, at) : sender || '—';
}
