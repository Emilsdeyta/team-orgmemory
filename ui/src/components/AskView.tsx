import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { askStream } from '../api';
import { citationNumbers } from '../citations';
import { newId, withLens, type Turn } from '../conversations';
import { formatDate, formatMs } from '../format';
import { useI18n } from '../i18n';
import type { AnswerBody, Persona, Plan, Source } from '../types';
import { Evidence, type EvidenceTab } from './Evidence';
import { Icon } from './Icon';

export const EXAMPLES = [
  { kind: 'ask.example.current', text: 'What is the latest status on approving Koch Hydrocarbon Co. for online trading under its incorporated entity name?' },
  { kind: 'ask.example.asof', text: 'As of 10 July 2000, when is the Associates PRC meeting taking place?' },
  { kind: 'ask.example.history', text: 'How has the Associates PRC meeting changed over time?' },
] as const;

const MAX_CHARS = 2000;

type TurnsUpdate = (update: (turns: Turn[]) => Turn[]) => void;

interface AskViewProps {
  persona: Persona | null;
  corpusNow: string | null;
  lens: string | null;
  initialQuestion?: string | null;
  onInitialAsked?: () => void;
  turns: Turn[];
  updateTurns: TurnsUpdate;
}

export function AskView({ persona, corpusNow, lens, initialQuestion, onInitialAsked, turns, updateTurns }: AskViewProps) {
  const { t, lang } = useI18n();
  const abort = useRef<AbortController | null>(null);
  const autoAsked = useRef(false);
  const thread = useRef<HTMLDivElement>(null);
  const running = turns.some((x) => x.finished === null);

  const patch = useCallback(
    (id: string, change: Partial<Turn>) => updateTurns((all) => all.map((x) => (x.id === id ? { ...x, ...change } : x))),
    [updateTurns],
  );

  const submit = useCallback(
    async (text: string) => {
      const question = text.trim();
      if (!question || !persona) return;
      abort.current?.abort();
      const ctrl = new AbortController();
      abort.current = ctrl;
      const id = newId();
      updateTurns((all) => [
        ...all.map((x) => (x.finished === null ? { ...x, finished: Date.now() } : x)),
        { id, question, lens, front: null, answer: null, error: null, started: Date.now(), finished: null },
      ]);
      requestAnimationFrame(() =>
        thread.current?.querySelector(`[data-turn="${id}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
      );
      try {
        await askStream(
          withLens(question, lens),
          persona.id,
          {
            onFront: (front) => patch(id, { front }),
            onAnswer: (answer) => patch(id, { answer, finished: Date.now() }),
          },
          ctrl.signal,
        );
      } catch (e) {
        if (ctrl.signal.aborted) return;
        const message = navigator.onLine ? (e as Error).message || t('error.generic') : t('error.offline');
        patch(id, { error: message, finished: Date.now() });
      }
    },
    [persona, lens, updateTurns, patch, t],
  );

  // Leaving this conversation (or this persona) cancels a request still in flight.
  useEffect(() => () => abort.current?.abort(), []);

  // A question from the link is asked once, as soon as the persona is known.
  useEffect(() => {
    if (initialQuestion && persona && !autoAsked.current) {
      autoAsked.current = true;
      onInitialAsked?.();
      void submit(initialQuestion);
    }
  }, [initialQuestion, onInitialAsked, persona, submit]);

  const stop = () => {
    abort.current?.abort();
    updateTurns((all) => all.map((x) => (x.finished === null ? { ...x, finished: Date.now() } : x)));
  };

  const composer = <Composer onSubmit={submit} onStop={stop} running={running} disabled={!persona} lens={lens} autoFocus={!turns.length} />;

  if (!turns.length) {
    return (
      <section className="ask is-empty" aria-label={t('nav.ask')}>
        <div className="hero">
          <span className="hero-mark" aria-hidden>
            <Icon name="clock" size={22} />
          </span>
          <h1>{t('ask.empty.title')}</h1>
          <p className="muted">{t('ask.empty.body')}</p>
        </div>
        {composer}
        <ul className="examples" aria-label={t('ask.examples')}>
          {EXAMPLES.map((ex) => (
            <li key={ex.text}>
              <button className="example" onClick={() => void submit(ex.text)} disabled={!persona}>
                <span className="eyebrow">{t(ex.kind)}</span>
                <span>{ex.text}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="muted small center">
          {corpusNow && (
            <>
              <Icon name="clock" size={13} /> {t('corpus.clock', { date: formatDate(corpusNow, lang) })} ·{' '}
            </>
          )}
          {t('ask.englishNote')}
        </p>
      </section>
    );
  }

  return (
    <section className="ask" aria-label={t('nav.ask')}>
      <div className="thread" ref={thread}>
        {turns.map((turn) => (
          <TurnView key={turn.id} turn={turn} corpusNow={corpusNow} persona={persona} />
        ))}
      </div>
      <div className="dock">
        {composer}
        <p className="hint muted small">{t('ask.hint')}</p>
      </div>
    </section>
  );
}

function Composer({
  onSubmit,
  onStop,
  running,
  disabled,
  lens,
  autoFocus,
}: {
  onSubmit: (text: string) => void;
  onStop: () => void;
  running: boolean;
  disabled: boolean;
  lens: string | null;
  autoFocus?: boolean;
}) {
  const { t, lang } = useI18n();
  const [draft, setDraft] = useState('');
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [draft]);

  const send = () => {
    if (!draft.trim() || disabled || running) return;
    onSubmit(draft);
    setDraft('');
  };

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        send();
      }}
    >
      <textarea
        ref={input}
        rows={1}
        value={draft}
        maxLength={MAX_CHARS}
        autoFocus={autoFocus}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          }
        }}
        placeholder={t('ask.placeholder')}
        aria-label={t('ask.placeholder')}
        disabled={disabled}
      />
      <div className="composer-bar">
        {lens ? (
          <span className="chip chip-lens" title={t('side.lens')}>
            <Icon name="calendar" size={13} /> {t('ask.lensChip', { date: formatDate(lens, lang) })}
          </span>
        ) : (
          <span className="chip chip-quiet" title={t('side.lens')}>
            <Icon name="clock" size={13} /> {t('side.lens.latest')}
          </span>
        )}
        {running ? (
          <button type="button" className="send is-stop" onClick={onStop} aria-label={t('ask.stop')} title={t('ask.stop')}>
            <Icon name="stop" size={14} />
          </button>
        ) : (
          <button type="submit" className="send" disabled={!draft.trim() || disabled} aria-label={t('ask.send')} title={t('ask.send')}>
            <Icon name="up" size={18} />
          </button>
        )}
      </div>
    </form>
  );
}

function TurnView({ turn, corpusNow, persona }: { turn: Turn; corpusNow: string | null; persona: Persona | null }) {
  const { t, lang } = useI18n();
  const [panel, setPanel] = useState<EvidenceTab | null>(null);
  const [activeDoc, setActiveDoc] = useState<string | null>(null);
  const [compare, setCompare] = useState(false);
  const evidence = useRef<HTMLDivElement>(null);
  const front = turn.answer ?? turn.front;
  const found = front?.found ?? false;

  const open = (tab: EvidenceTab, docId: string | null = null) => {
    setPanel(tab);
    setActiveDoc(docId);
    requestAnimationFrame(() => {
      const target = docId ? evidence.current?.querySelector<HTMLElement>(`[data-doc="${CSS.escape(docId)}"]`) : evidence.current;
      target?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  };
  const toggle = (tab: EvidenceTab) => (panel === tab ? setPanel(null) : open(tab));

  const sourceCount = turn.answer ? turn.answer.sources.length : (front?.timeline.length ?? 0);
  const versionCount = front?.timeline.length ?? 0;

  return (
    <article className="turn" data-turn={turn.id}>
      <div className="msg-user">
        {turn.lens && (
          <span className="chip chip-lens">
            <Icon name="calendar" size={12} /> {t('ask.lensChip', { date: formatDate(turn.lens, lang) })}
          </span>
        )}
        <p>{turn.question}</p>
      </div>

      <div className="msg-bot">
        <span className="bot-mark" aria-hidden>
          <Icon name="clock" size={15} />
        </span>
        <div className="bot-body">
          <div className="meta-row">
            {front?.plan && <ReadingAs plan={front.plan} corpusNow={corpusNow} />}
            <Progress turn={turn} />
          </div>

          {persona?.restricted && front && (
            <p className="scope-note">
              <Icon name="lock" size={13} /> {t('banner.scope', { who: persona.alias })}
            </p>
          )}

          {found && front?.resolution?.changed && front.resolution.as_of && front.resolution.current && (
            <ChangedBanner
              asOf={front.resolution.as_of}
              current={front.resolution.current}
              onCompare={() => {
                setCompare(true);
                open('timeline');
              }}
            />
          )}

          <AnswerBlock turn={turn} activeDoc={activeDoc} onCite={(d) => open('sources', d)} />

          {found && (
            <div className="answer-actions">
              <button className={`pill ${panel === 'sources' ? 'is-on' : ''}`} onClick={() => toggle('sources')} aria-expanded={panel === 'sources'}>
                <Icon name="mail" size={14} /> {t('evidence.sources')} <span className="count">{sourceCount}</span>
              </button>
              <button className={`pill ${panel === 'timeline' ? 'is-on' : ''}`} onClick={() => toggle('timeline')} aria-expanded={panel === 'timeline'}>
                <Icon name="clock" size={14} /> {t('evidence.timeline')} <span className="count">{versionCount}</span>
              </button>
              {turn.answer && <CopyButton answer={turn.answer} />}
            </div>
          )}

          {panel && (
            <div ref={evidence} className="evidence-slot">
              <Evidence
                front={front}
                answer={turn.answer}
                tab={panel}
                onTab={setPanel}
                activeDoc={activeDoc}
                onActivate={setActiveDoc}
                compare={compare}
                onCompare={setCompare}
                loading={!front}
                hideTabs
              />
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

function ReadingAs({ plan, corpusNow }: { plan: Plan; corpusNow: string | null }) {
  const { t, lang } = useI18n();
  const [start, end] = plan.window;
  let text: string;
  if (plan.intent === 'history') text = t('reading.history');
  else if (plan.intent === 'current' || !plan.explicit_date) text = t('reading.current', { date: formatDate(corpusNow ?? end, lang) });
  else if (start.slice(0, 10) === end.slice(0, 10)) text = t('reading.as_of', { date: formatDate(end, lang) });
  else text = t('reading.as_of', { date: t('reading.window', { start: formatDate(start, lang), end: formatDate(end, lang) }) });
  return (
    <span className="chip" title={t('reading.label')}>
      <Icon name="clock" size={13} /> {text}
    </span>
  );
}

function Progress({ turn }: { turn: Turn }) {
  const { t } = useI18n();
  const [now, setNow] = useState(() => Date.now());
  const running = turn.finished === null;

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setNow(Date.now()), 200);
    return () => clearInterval(id);
  }, [running]);

  if (!running) {
    const total = Object.values((turn.answer ?? turn.front)?.timings_ms ?? {}).reduce((a, b) => a + b, 0);
    return total ? <span className="timing muted small">{formatMs(total)}</span> : null;
  }
  const label = turn.front ? t('progress.answer') : t('progress.sources');
  return (
    <span className="working small" role="status">
      <span className="spinner" aria-hidden /> {label} · {formatMs(now - turn.started)}
    </span>
  );
}

function ChangedBanner({ asOf, current, onCompare }: { asOf: Source; current: Source; onCompare: () => void }) {
  const { t, lang } = useI18n();
  return (
    <div className="banner-changed" role="status">
      <Icon name="change" size={16} />
      <p>
        <strong>{t('banner.changed.title')}.</strong>{' '}
        {t('banner.changed.body', { asOf: formatDate(asOf.date, lang), current: formatDate(current.date, lang) })}
      </p>
      <button className="link-button small" onClick={onCompare}>
        {t('banner.compare')}
      </button>
    </div>
  );
}

function AnswerBlock({ turn, activeDoc, onCite }: { turn: Turn; activeDoc: string | null; onCite: (docId: string) => void }) {
  const { t } = useI18n();
  const answer = turn.answer;
  const front = answer ?? turn.front;
  const numbers = useMemo(() => citationNumbers(answer), [answer]);
  const sourceById = useMemo(() => new Map((answer?.sources ?? []).map((s) => [s.doc_id, s])), [answer]);

  if (turn.error) {
    return (
      <p className="answer is-error" role="alert">
        <Icon name="alert" size={16} /> {t('answer.error', { error: turn.error })}
      </p>
    );
  }
  if (front && !front.found) {
    return (
      <div className="answer is-empty" aria-live="polite">
        <strong>{t('answer.notFound.title')}</strong>
        <p className="muted">{t('answer.notFound.body')}</p>
      </div>
    );
  }
  if (!answer) {
    if (turn.finished !== null) return null; // stopped
    return (
      <div className="answer is-loading" aria-busy="true">
        <div className="skeleton" />
        <div className="skeleton short" />
        {turn.front && <p className="muted small">{t('answer.waiting')}</p>}
      </div>
    );
  }
  return (
    <p className="answer" aria-live="polite">
      {answer.sentences.map((s, i) => (
        <span key={i} className={s.sources.length ? 'sentence' : 'sentence is-unsupported'} title={s.sources.length ? undefined : t('answer.unsupported')}>
          {s.text}
          {s.sources.map((d) => {
            const src = sourceById.get(d);
            const n = numbers.get(d)!;
            return (
              <button key={d} className={`cite ${activeDoc === d ? 'is-active' : ''}`} onClick={() => onCite(d)} aria-label={t('answer.cite', { n })}>
                {n}
                {src && (
                  <span className="cite-peek" role="tooltip">
                    <span className="peek-meta">
                      {src.date} · {src.subject}
                    </span>
                    <span className="peek-text">{src.excerpt}</span>
                  </span>
                )}
              </button>
            );
          })}{' '}
        </span>
      ))}
    </p>
  );
}

function CopyButton({ answer }: { answer: AnswerBody }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    const numbers = citationNumbers(answer);
    const lines = answer.sentences.map((s) => s.text + s.sources.map((d) => ` [${numbers.get(d)}]`).join(''));
    const refs = answer.sources.map((s) => `[${numbers.get(s.doc_id)}] ${s.date} · ${s.sender} · ${s.subject}`);
    try {
      await navigator.clipboard.writeText([lines.join(' '), '', ...refs].join('\n'));
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked (http on a phone): nothing to do */
    }
  };
  return (
    <button className="pill ghost" onClick={copy}>
      <Icon name={copied ? 'check' : 'copy'} size={14} /> {copied ? t('answer.copied') : t('answer.copy')}
    </button>
  );
}
