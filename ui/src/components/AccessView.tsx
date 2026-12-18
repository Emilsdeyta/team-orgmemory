import { useRef, useState } from 'react';
import { api } from '../api';
import { formatDate, formatMs } from '../format';
import { roleLabel, useI18n } from '../i18n';
import type { Front, Persona } from '../types';
import { Icon } from './Icon';

const EXAMPLE = 'What is the latest status on approving Koch Hydrocarbon Co. for online trading under its incorporated entity name?';

type Cell = { state: 'waiting' } | { state: 'running' } | { state: 'done'; body: Front } | { state: 'error'; message: string };

export function AccessView({ personas }: { personas: Persona[] }) {
  const { t, lang } = useI18n();
  const [question, setQuestion] = useState(EXAMPLE);
  const [cells, setCells] = useState<Record<string, Cell>>({});
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);

  // One persona at a time: the server answers them in turn anyway, and the columns fill left to right.
  const run = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy(true);
    setCells(Object.fromEntries(personas.map((p) => [p.id, { state: 'waiting' } as Cell])));
    for (const p of personas) {
      if (ctrl.signal.aborted) break;
      setCells((c) => ({ ...c, [p.id]: { state: 'running' } }));
      try {
        const body = await api.timeline(q, p.id, ctrl.signal);
        setCells((c) => ({ ...c, [p.id]: { state: 'done', body } }));
      } catch (err) {
        if (ctrl.signal.aborted) break;
        setCells((c) => ({ ...c, [p.id]: { state: 'error', message: (err as Error).message } }));
      }
    }
    setBusy(false);
  };

  return (
    <section className="access-view">
      <header className="view-head">
        <h1>{t('access.title')}</h1>
        <p className="muted">{t('access.intro')}</p>
      </header>
      <form className="composer composer-row" onSubmit={run}>
        <Icon name="shield" size={20} />
        <input value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={2000} aria-label={t('ask.placeholder')} />
        <button className="button primary" disabled={busy || !question.trim() || !personas.length}>
          {busy ? <span className="spinner" aria-hidden /> : null} {t('access.run')}
        </button>
      </form>

      <div className="persona-grid">
        {personas.map((p) => {
          const cell = cells[p.id];
          return (
            <article key={p.id} className="card persona-card">
              <header>
                <span className="avatar" aria-hidden>
                  {p.alias.slice(0, 1).toUpperCase()}
                </span>
                <div>
                  <strong>{p.alias}</strong>
                  <span className="muted small">
                    {roleLabel(t, p.role)}
                    {p.departments.length ? ` · ${p.departments.join(', ')}` : ''}
                  </span>
                </div>
                <span className={`badge ${p.restricted ? 'badge-limited' : 'badge-all'}`}>
                  <Icon name={p.restricted ? 'lock' : 'globe'} size={12} /> {p.restricted ? t('access.limited') : t('access.all')}
                </span>
              </header>
              {!cell && <p className="muted small">—</p>}
              {cell?.state === 'waiting' && <p className="muted small">…</p>}
              {cell?.state === 'running' && <div className="skeleton" />}
              {cell?.state === 'error' && (
                <p className="is-error small">
                  <Icon name="alert" size={14} /> {cell.message}
                </p>
              )}
              {cell?.state === 'done' &&
                (cell.body.found ? (
                  <>
                    <p className="result-line is-found">
                      <Icon name="check" size={16} /> {t('access.found', { n: cell.body.timeline.length })}
                    </p>
                    <ul className="mini-versions">
                      {cell.body.timeline.map((v) => (
                        <li key={v.doc_id} className={v.is_current ? 'is-current' : ''}>
                          <time dateTime={v.date}>{formatDate(v.date, lang)}</time>
                          <span>{v.subject}</span>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : (
                  <p className="result-line">
                    <Icon name="search" size={16} /> {t('access.notFound')}
                  </p>
                ))}
              {cell?.state === 'done' && (
                <p className="muted small">{formatMs(Object.values(cell.body.timings_ms).reduce((a, b) => a + b, 0))}</p>
              )}
            </article>
          );
        })}
      </div>
      <p className="muted small note">
        <Icon name="shield" size={14} /> {t('access.note')}
      </p>
    </section>
  );
}
