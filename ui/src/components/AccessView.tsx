import { useRef, useState } from 'react';
import { api } from '../api';
import { withLens } from '../conversations';
import { formatDate } from '../format';
import { roleLabel, useI18n } from '../i18n';
import type { Front, Persona } from '../types';
import { Icon } from './Icon';

const EXAMPLE = 'What is the latest status on approving Koch Hydrocarbon Co. for online trading under its incorporated entity name?';

type Cell = { state: 'waiting' } | { state: 'running' } | { state: 'done'; body: Front } | { state: 'error'; message: string };

export function AccessView({ personas, lens }: { personas: Persona[]; lens: string | null }) {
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
        const body = await api.timeline(withLens(q, lens), p.id, ctrl.signal);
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

      <div className="table-wrap">
        <table className="access-table">
          <thead>
            <tr>
              <th scope="col">{t('access.col.persona')}</th>
              <th scope="col">{t('access.col.scope')}</th>
              <th scope="col">{t('access.col.result')}</th>
              <th scope="col">{t('access.col.versions')}</th>
            </tr>
          </thead>
          <tbody>
            {personas.map((p) => {
              const cell = cells[p.id];
              const done = cell?.state === 'done' ? cell.body : null;
              return (
                <tr key={p.id} className={done ? (done.found ? 'is-found' : 'is-none') : ''}>
                  <th scope="row">
                    <span className="avatar" aria-hidden>
                      {p.alias.slice(0, 1).toUpperCase()}
                    </span>
                    <span className="who">
                      <strong>{p.alias}</strong>
                      <span className="muted small">
                        {roleLabel(t, p.role)}
                        {p.departments.length ? ` · ${p.departments.join(', ')}` : ''}
                      </span>
                    </span>
                  </th>
                  <td>
                    <span className="tag tag-neutral">
                      <Icon name={p.restricted ? 'lock' : 'globe'} size={12} /> {p.restricted ? t('access.limited') : t('access.all')}
                    </span>
                  </td>
                  <td>
                    {!cell && <span className="muted">—</span>}
                    {cell?.state === 'waiting' && <span className="muted">…</span>}
                    {cell?.state === 'running' && <span className="spinner" aria-label="…" />}
                    {cell?.state === 'error' && (
                      <span className="is-error small">
                        <Icon name="alert" size={14} /> {cell.message}
                      </span>
                    )}
                    {done &&
                      (done.found ? (
                        <span className="result is-found">
                          <Icon name="check" size={14} /> {t('access.found', { n: done.timeline.length })}
                        </span>
                      ) : (
                        <span className="result">{t('access.notFound')}</span>
                      ))}
                  </td>
                  <td>
                    {done?.found && (
                      <ul className="mini-versions">
                        {done.timeline.map((v) => (
                          <li key={v.doc_id} className={v.is_current ? 'is-current' : ''}>
                            <time dateTime={v.date}>{formatDate(v.date, lang)}</time>
                            <span>{v.subject}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small note">
        <Icon name="shield" size={14} /> {t('access.note')}
      </p>
    </section>
  );
}
