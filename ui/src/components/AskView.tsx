import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { askStream } from '../api';
import { citationNumbers } from '../citations';
import { newId, withLens, type Turn } from '../conversations';
import { formatDate, formatMs, shortDate } from '../format';
import { roleLabel, useI18n } from '../i18n';
import type { AnswerBody, Front, Me, Persona, Plan, Source } from '../types';
import { Evidence, type EvidenceTab } from './Evidence';
import { Icon } from './Icon';

export const EXAMPLES = [
  { kind: 'ask.example.current', text: 'What is the latest status on approving Koch Hydrocarbon Co. for online trading under its incorporated entity name?' },
  { kind: 'ask.example.asof', text: 'As of 10 July 2000, when is the Associates PRC meeting taking place?' },
  { kind: 'ask.example.history', text: 'How has the Associates PRC meeting changed over time?' },
] as const;

const QUICK = ['ask.quick.who', 'ask.quick.access', 'ask.quick.help'] as const;

const MAX_CHARS = 2000;

type Translate = ReturnType<typeof useI18n>['t'];

/** One sentence on what this account may read, from its role and departments. */
export function accessText(t: Translate, role: string, departments: string[]): string {
  if (role === 'executive') return t('access.read.all');
  const deps = departments.map((d) => d.replace(/_/g, ' ')).join(', ');
  if (role === 'head' && deps) return t('access.read.head', { deps });
  return t('access.read.own');
}

type TurnsUpdate = (update: (turns: Turn[]) => Turn[]) => void;

interface AskViewProps {
  persona: Persona | null;
  personas: Persona[];
  onPersona: (id: string) => void;
  corpusNow: string | null;
  lens: string | null;
  onLens: (date: string | null) => void;
  me?: Me | null;
  initialQuestion?: string | null;
  onInitialAsked?: () => void;
  turns: Turn[];
  updateTurns: TurnsUpdate;
}

export function AskView(props: AskViewProps) {
  const { persona, corpusNow, lens, initialQuestion, onInitialAsked, turns, updateTurns } = props;
  const { t } = useI18n();
  const abort = useRef<AbortController | null>(null);
  const autoAsked = useRef(false);
  const thread = useRef<HTMLDivElement>(null);
  const running = turns.some((x) => x.finished === null);
  const greetName = props.me?.first_name;
  // Earlier questions of this conversation, as they were searched; small talk is not a topic.
  const context = useMemo(
    () =>
      turns
        .filter((x) => !x.answer?.smalltalk && !x.error)
        .map((x) => x.answer?.asked_as ?? x.front?.asked_as ?? x.question),
    [turns],
  );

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
            onStatus: (status) => patch(id, { status }),
            onAnswer: (answer) => patch(id, { answer, finished: Date.now() }),
          },
          ctrl.signal,
          context,
        );
      } catch (e) {
        if (ctrl.signal.aborted) return;
        const message = navigator.onLine ? (e as Error).message || t('error.generic') : t('error.offline');
        patch(id, { error: message, finished: Date.now() });
      }
    },
    [persona, lens, updateTurns, patch, t, context],
  );

  useEffect(() => () => abort.current?.abort(), []);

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

  const composer = (
    <Composer
      onSubmit={submit}
      onStop={stop}
      running={running}
      disabled={!persona}
      autoFocus={!turns.length}
      persona={persona}
      personas={props.personas}
      onPersona={props.onPersona}
      lens={lens}
      onLens={props.onLens}
      corpusNow={corpusNow}
    />
  );

  if (!turns.length) {
    return (
      <section className="ask is-empty" aria-label={t('nav.ask')}>
        <div className="hero">
          <h1>{greetName ? t('ask.welcome.title', { name: greetName }) : t('ask.empty.title')}</h1>
          <p className="muted">{t('ask.welcome.body')}</p>
          {persona && (
            <p className="hero-scope">
              <Icon name={persona.restricted ? 'lock' : 'check'} size={13} /> {accessText(t, persona.role, persona.departments)}
            </p>
          )}
        </div>
        {composer}
        <div className="quick" role="group" aria-label={t('ask.quick')}>
          {QUICK.map((k) => (
            <button key={k} className="chip" onClick={() => void submit(t(k))} disabled={!persona}>
              {t(k)}
            </button>
          ))}
        </div>
        <ul className="examples" aria-label={t('ask.examples')}>
          {EXAMPLES.map((ex) => (
            <li key={ex.text}>
              <button className="example" onClick={() => void submit(ex.text)} disabled={!persona}>
                <span className="example-kind">{t(ex.kind)}</span>
                <span className="example-text">{ex.text}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="muted small center measure">{t('ask.englishNote')}</p>
      </section>
    );
  }

  return (
    <section className="ask" aria-label={t('nav.ask')}>
      <div className="thread" ref={thread}>
        {turns.map((turn) => (
          <TurnView key={turn.id} turn={turn} corpusNow={corpusNow} persona={persona} me={props.me ?? null} />
        ))}
      </div>
      <div className="dock">{composer}</div>
    </section>
  );
}

/* ------------------------------------------------------------------ composer */

interface ComposerProps {
  onSubmit: (text: string) => void;
  onStop: () => void;
  running: boolean;
  disabled: boolean;
  autoFocus?: boolean;
  persona: Persona | null;
  personas: Persona[];
  onPersona: (id: string) => void;
  lens: string | null;
  onLens: (date: string | null) => void;
  corpusNow: string | null;
}

function Composer(p: ComposerProps) {
  const { t } = useI18n();
  const [draft, setDraft] = useState('');
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [draft]);

  const send = () => {
    if (!draft.trim() || p.disabled || p.running) return;
    p.onSubmit(draft);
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
        autoFocus={p.autoFocus}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          }
        }}
        placeholder={t('ask.placeholder')}
        aria-label={t('ask.placeholder')}
        disabled={p.disabled}
      />
      <div className="composer-bar">
        {p.personas.length > 1 && <PersonaChip persona={p.persona} personas={p.personas} onPersona={p.onPersona} />}
        <LensChip lens={p.lens} onLens={p.onLens} corpusNow={p.corpusNow} />
        <span className="spacer" />
        {p.running ? (
          <button type="button" className="send is-stop" onClick={p.onStop} aria-label={t('ask.stop')} title={t('ask.stop')}>
            <Icon name="stop" size={14} />
          </button>
        ) : (
          <button type="submit" className="send" disabled={!draft.trim() || p.disabled} aria-label={t('ask.send')} title={t('ask.send')}>
            <Icon name="up" size={18} />
          </button>
        )}
      </div>
    </form>
  );
}

/** A native select dressed as a chip: keyboard, screen readers and phones get the platform picker. */
function PersonaChip({ persona, personas, onPersona }: { persona: Persona | null; personas: Persona[]; onPersona: (id: string) => void }) {
  const { t } = useI18n();
  return (
    <label className="chip-select" title={t('top.persona')}>
      <Icon name={persona?.restricted ? 'lock' : 'user'} size={14} />
      <span className="chip-value">{persona ? persona.alias : '—'}</span>
      <Icon name="chevron" size={14} />
      <select value={persona?.id ?? ''} onChange={(e) => onPersona(e.target.value)} aria-label={t('top.persona')}>
        {personas.map((x) => (
          <option key={x.id} value={x.id}>
            {x.alias} · {roleLabel(t, x.role)}
          </option>
        ))}
      </select>
    </label>
  );
}

function LensChip({ lens, onLens, corpusNow }: { lens: string | null; onLens: (d: string | null) => void; corpusNow: string | null }) {
  const { t, lang } = useI18n();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !box.current?.contains(e.target as Node)) setOpen(false);
    };
    addEventListener('mousedown', close);
    addEventListener('keydown', close);
    return () => {
      removeEventListener('mousedown', close);
      removeEventListener('keydown', close);
    };
  }, [open]);

  const max = corpusNow?.slice(0, 10);
  return (
    <div className="lens" ref={box}>
      <button
        type="button"
        className={`chip-button ${lens ? 'is-past' : ''}`}
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={t('side.lens')}
      >
        <Icon name={lens ? 'calendar' : 'clock'} size={14} />
        <span className="chip-value">{lens ? t('ask.lensChip', { date: formatDate(lens, lang) }) : t('side.lens.latest')}</span>
        <Icon name="chevron" size={14} />
      </button>
      {open && (
        <div className="popover" role="dialog" aria-label={t('side.lens')}>
          <p className="popover-title">{t('side.lens')}</p>
          <button
            type="button"
            className={`option ${!lens ? 'is-on' : ''}`}
            onClick={() => {
              onLens(null);
              setOpen(false);
            }}
          >
            <Icon name="clock" size={14} /> {t('side.lens.latest')}
            {max && <span className="muted small"> · {formatDate(max, lang)}</span>}
          </button>
          <label className={`option ${lens ? 'is-on' : ''}`}>
            <Icon name="calendar" size={14} /> {t('lens.pick')}
            <input type="date" value={lens ?? ''} min="1997-01-01" max={max} onChange={(e) => onLens(e.target.value || null)} />
          </label>
          <p className="muted small">{t('side.lens.help')}</p>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ one question and its answer */

function TurnView({ turn, corpusNow, persona, me }: { turn: Turn; corpusNow: string | null; persona: Persona | null; me: Me | null }) {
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
  const res = front?.resolution;

  return (
    <article className="turn" data-turn={turn.id}>
      <div className="msg-user">
        {turn.lens && (
          <span className="tag tag-time">
            <Icon name="calendar" size={12} /> {t('ask.lensChip', { date: formatDate(turn.lens, lang) })}
          </span>
        )}
        <p>{turn.question}</p>
      </div>

      <div className="msg-bot">
        <div className="meta-row">
          {front?.plan && <ReadingAs plan={front.plan} corpusNow={corpusNow} />}
          <Progress turn={turn} />
          {persona?.restricted && front && (
            <span className="tag tag-neutral" title={t('banner.scope', { who: persona.alias })}>
              <Icon name="lock" size={12} /> {t('access.limited')}
            </span>
          )}
        </div>

        {front?.followup && (
          <p className="muted small followup">
            <Icon name="chat" size={12} /> {t('ask.followup')}
          </p>
        )}
        <AnswerBlock turn={turn} activeDoc={activeDoc} onCite={(d) => open('sources', d)} me={me} />

        {found && front && front.timeline.length > 0 && (
          <Ribbon front={front} corpusNow={corpusNow} onOpen={() => open('timeline')} />
        )}

        {found && res?.changed && res.as_of && res.current && (
          <ChangedLine
            current={res.current}
            onCompare={() => {
              setCompare(true);
              open('timeline');
            }}
          />
        )}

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
    <span className="tag tag-time" title={t('reading.label')}>
      <Icon name="clock" size={12} /> {text}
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
    return total >= 50 ? <span className="timing">{formatMs(total)}</span> : null;
  }
  const label = turn.front ? t('progress.answer') : t('progress.sources');
  return (
    <span className="working" role="status">
      <span className="spinner" aria-hidden /> {label} · {formatMs(now - turn.started)}
    </span>
  );
}

/** Versions as dots on a date axis, the asked date as a needle and the valid span shaded. */
function Ribbon({ front, corpusNow, onOpen }: { front: Front; corpusNow: string | null; onOpen: () => void }) {
  const { t, lang } = useI18n();
  const versions = front.timeline;
  const plan = front.plan;
  const asked = plan && plan.intent === 'as_of' && plan.explicit_date ? plan.window[1].slice(0, 10) : (corpusNow ?? '').slice(0, 10);
  const day = (iso: string) => Date.parse(iso.slice(0, 10));
  const points = versions.map((v) => day(v.date));
  const lo = Math.min(...points, asked ? day(asked) : Infinity);
  const hi = Math.max(...points, asked ? day(asked) : -Infinity);
  const span = Math.max(hi - lo, 1);
  const pos = (ms: number) => (versions.length === 1 && !asked ? 50 : 4 + ((ms - lo) / span) * 92);

  const validIdx = versions.findIndex((v) => v.is_as_of);
  const valid = validIdx >= 0 ? versions[validIdx] : versions[versions.length - 1];
  const next = versions[versions.indexOf(valid) + 1];
  const changedLater = !!next;

  return (
    <button className="ribbon" onClick={onOpen} aria-label={t('ribbon.label')}>
      <span className="ribbon-track" aria-hidden>
        <span
          className={`ribbon-valid ${changedLater ? 'is-changed' : ''}`}
          style={{ left: `${pos(day(valid.date))}%`, right: `${100 - (next ? pos(day(next.date)) : 96)}%` }}
        />
        {versions.map((v) => (
          <span
            key={v.doc_id}
            className={`ribbon-dot ${v.is_current ? 'is-current' : ''} ${v.is_as_of ? 'is-asof' : ''}`}
            style={{ left: `${pos(day(v.date))}%` }}
            title={`${formatDate(v.date, lang)} · ${v.subject}`}
          />
        ))}
        {asked && <span className="ribbon-needle" style={{ left: `${pos(day(asked))}%` }} title={`${t('ribbon.asked')}: ${formatDate(asked, lang)}`} />}
      </span>
      <span className="ribbon-caption">
        {next
          ? t('ribbon.valid', { from: shortDate(valid.date, lang), to: shortDate(next.date, lang) })
          : t('ribbon.validNow', { from: shortDate(valid.date, lang) })}
      </span>
    </button>
  );
}

function ChangedLine({ current, onCompare }: { current: Source; onCompare: () => void }) {
  const { t, lang } = useI18n();
  return (
    <div className="changed-line" role="status">
      <Icon name="change" size={14} />
      <span>
        <strong>{t('banner.changed.title')}</strong> · {t('banner.changed.body', { current: formatDate(current.date, lang) })}
      </span>
      <button className="link-button small" onClick={onCompare}>
        {t('banner.compare')} →
      </button>
    </div>
  );
}

function AnswerBlock({ turn, activeDoc, onCite, me }: { turn: Turn; activeDoc: string | null; onCite: (docId: string) => void; me: Me | null }) {
  const { t, lang } = useI18n();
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
  if (answer?.smalltalk) {
    const name = me?.first_name ?? '';
    const about = answer.about ?? (me ? { role: me.role, departments: [] } : null);
    const access = about ? accessText(t, about.role, about.departments) : '';
    const text =
      answer.smalltalk === 'identity'
        ? t('smalltalk.identity', { name: me?.display_name ?? name, title: me?.title || roleLabel(t, about?.role ?? ''), access })
        : answer.smalltalk === 'access'
          ? t('smalltalk.access', { access })
          : answer.smalltalk === 'help'
            ? t('smalltalk.help')
            : t(answer.smalltalk === 'thanks' ? 'smalltalk.thanks' : 'smalltalk.greeting', { name });
    return <p className="answer">{text}</p>;
  }
  if (turn.finished !== null && !answer && !turn.front) {
    return <p className="muted small">{t('ask.stopped')}</p>;
  }
  if (answer?.general) {
    return (
      <div className="answer is-general" aria-live="polite">
        <p className="general-label muted small">
          <Icon name="globe" size={14} /> {t('answer.general')}
        </p>
        <p>{answer.sentences.map((s) => s.text).join(' ')}</p>
      </div>
    );
  }
  // while the answer is on its way a "not found" front may still turn into a general answer
  if (front && !front.found && (answer || turn.finished !== null)) {
    return (
      <div className="answer is-empty" aria-live="polite">
        <strong>{t('answer.notFound.title')}</strong>
        <p className="muted">{t('answer.notFound.body')}</p>
      </div>
    );
  }
  if (!answer) {
    if (turn.finished !== null) return null;
    return (
      <div className="answer is-loading" aria-busy="true">
        <div className="skeleton" />
        <div className="skeleton short" />
        <p className="muted small status-line">
          <span className="pulse" aria-hidden="true" />
          {turn.status === 'general'
            ? t('ask.status.general')
            : turn.front
              ? turn.front.found
                ? t('ask.status.writing', { n: Math.max(turn.front.timeline.length, 1) })
                : t('ask.status.checking')
              : t('ask.status.searching')}
        </p>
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
                {src && <span className="cite-date"> · {shortDate(src.date, lang)}</span>}
                {src && (
                  <span className="cite-peek" role="tooltip">
                    <span className="peek-meta">
                      {formatDate(src.date, lang)} · {src.subject}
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
      /* clipboard blocked (http on a phone) */
    }
  };
  return (
    <button className="pill ghost" onClick={copy} aria-label={t('answer.copy')} title={t('answer.copy')}>
      <Icon name={copied ? 'check' : 'copy'} size={14} /> <span className="pill-label">{copied ? t('answer.copied') : t('answer.copy')}</span>
    </button>
  );
}
