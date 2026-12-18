import { useRef, useState } from 'react';
import { api } from '../api';
import { useI18n } from '../i18n';
import type { Persona, SummaryBody } from '../types';
import { Icon } from './Icon';

const MAX_CHARS = 60_000; // src/orgmemory/app/summarize.py MAX_CHARS

export function SummaryView({ persona }: { persona: Persona | null }) {
  const { t } = useI18n();
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummaryBody | null>(null);
  const abort = useRef<AbortController | null>(null);

  const run = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!persona || !text.trim()) return;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.summarize(text, title, persona.id, ctrl.signal));
    } catch (err) {
      if (!ctrl.signal.aborted) setError((err as Error).message || t('error.generic'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="summary-view">
      <header className="view-head">
        <h1>{t('summary.title')}</h1>
        <p className="muted">{t('summary.intro')}</p>
      </header>
      <div className="two-col">
        <form className="card form" onSubmit={run}>
          <label>
            <span>{t('summary.docTitle')}</span>
            <input value={title} maxLength={300} onChange={(e) => setTitle(e.target.value)} />
          </label>
          <label>
            <span>{t('summary.text')}</span>
            <textarea rows={14} value={text} maxLength={MAX_CHARS} onChange={(e) => setText(e.target.value)} />
            <span className="muted small counter">{t('summary.chars', { n: text.length.toLocaleString(), max: MAX_CHARS.toLocaleString() })}</span>
          </label>
          <button className="button primary" disabled={busy || !text.trim() || !persona}>
            {busy ? <span className="spinner" aria-hidden /> : <Icon name="summary" />} {t('summary.run')}
          </button>
        </form>

        <div className="card summary-result" aria-live="polite" aria-busy={busy}>
          {error && (
            <p className="is-error" role="alert">
              <Icon name="alert" /> {t('answer.error', { error })}
            </p>
          )}
          {busy && (
            <>
              <div className="skeleton" />
              <div className="skeleton" />
              <div className="skeleton short" />
            </>
          )}
          {result && (
            <>
              <h2>{result.title || t('summary.result')}</h2>
              <p className="answer-text">
                {result.summary.map((s, i) => (
                  <span key={i} className={s.supported ? 'sentence' : 'sentence is-unsupported'} title={s.supported ? undefined : t('summary.unsupported')}>
                    {s.text}{' '}
                  </span>
                ))}
              </p>
              <ItemList title={t('summary.decisions')} items={result.decisions} icon="check" />
              <ItemList title={t('summary.tasks')} items={result.tasks} icon="plus" />
            </>
          )}
          {!busy && !result && !error && <p className="muted">{t('summary.intro')}</p>}
        </div>
      </div>
    </section>
  );
}

function ItemList({ title, items, icon }: { title: string; items: string[]; icon: 'check' | 'plus' }) {
  const { t } = useI18n();
  return (
    <section className="item-list">
      <h3 className="eyebrow">{title}</h3>
      {items.length ? (
        <ul>
          {items.map((it, i) => (
            <li key={i}>
              <Icon name={icon} size={14} /> {it}
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted small">{t('summary.none')}</p>
      )}
    </section>
  );
}
