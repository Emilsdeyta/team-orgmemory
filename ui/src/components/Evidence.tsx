import { useState } from 'react';
import { citationNumbers } from '../citations';
import { diffWords } from '../diff';
import { formatDate, senderName } from '../format';
import { useI18n } from '../i18n';
import type { AnswerBody, Front, Source, Version } from '../types';
import { Icon } from './Icon';

export type EvidenceTab = 'sources' | 'timeline';

interface Props {
  front: Front | null;
  answer: AnswerBody | null;
  tab: EvidenceTab;
  onTab: (tab: EvidenceTab) => void;
  activeDoc: string | null;
  onActivate: (docId: string | null) => void;
  compare: boolean;
  onCompare: (on: boolean) => void;
  loading: boolean;
  hideTabs?: boolean; // the answer's own buttons switch the tab
}

export function Evidence(props: Props) {
  const { t } = useI18n();
  const { front, answer, tab, onTab } = props;
  const versions = front?.timeline ?? [];
  // Before the answer: the versions the resolver found. After it: the sources the answer cites.
  const sources: Source[] = answer ? answer.sources : versions;
  const numbers = citationNumbers(answer);
  const ordered = answer ? [...sources].sort((a, b) => numbers.get(a.doc_id)! - numbers.get(b.doc_id)!) : sources;

  return (
    <div className="evidence card">
      <div className="segmented" role="tablist" aria-label={t('evidence.sources')} hidden={props.hideTabs}>
        <button role="tab" aria-selected={tab === 'sources'} onClick={() => onTab('sources')}>
          <Icon name="mail" size={16} /> {t('evidence.sources')}
          {sources.length > 0 && <span className="count">{sources.length}</span>}
        </button>
        <button role="tab" aria-selected={tab === 'timeline'} onClick={() => onTab('timeline')}>
          <Icon name="clock" size={16} /> {t('evidence.timeline')}
          {versions.length > 0 && <span className="count">{versions.length}</span>}
        </button>
      </div>

      <div role="tabpanel" className="evidence-body">
        {props.loading ? (
          <div className="skeleton-list">
            <div className="skeleton" />
            <div className="skeleton" />
          </div>
        ) : tab === 'sources' ? (
          ordered.length ? (
            <ol className="source-list">
              {ordered.map((s) => (
                <SourceCard
                  key={s.doc_id}
                  source={s}
                  n={answer ? numbers.get(s.doc_id) : undefined}
                  active={props.activeDoc === s.doc_id}
                  onActivate={props.onActivate}
                />
              ))}
            </ol>
          ) : (
            <p className="muted">{t('evidence.empty')}</p>
          )
        ) : (
          <Timeline front={front} compare={props.compare} onCompare={props.onCompare} />
        )}
      </div>
    </div>
  );
}

function SourceCard({
  source,
  n,
  active,
  onActivate,
}: {
  source: Source;
  n?: number;
  active: boolean;
  onActivate: (docId: string | null) => void;
}) {
  const { t, lang } = useI18n();
  const [open, setOpen] = useState(false);
  const long = source.excerpt.length > 160;
  return (
    <li
      className={`source ${active ? 'is-active' : ''}`}
      data-doc={source.doc_id}
      tabIndex={-1}
      onMouseEnter={() => onActivate(source.doc_id)}
      onMouseLeave={() => onActivate(null)}
    >
      <div className="source-head">
        {n !== undefined && <span className="source-n">{n}</span>}
        <div className="source-title">
          <strong>{source.subject || '—'}</strong>
          <span className="muted small">
            <time dateTime={source.date}>{formatDate(source.date, lang)}</time> ·{' '}
            <span title={source.sender}>{senderName(source.sender)}</span>
          </span>
        </div>
      </div>
      <blockquote className={`excerpt ${open || !long ? '' : 'is-clamped'}`}>{source.excerpt}</blockquote>
      {long && (
        <button className="link-button small" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? t('evidence.close') : t('evidence.open')}
        </button>
      )}
      <span className="doc-id muted small">{source.doc_id}</span>
    </li>
  );
}

function Timeline({ front, compare, onCompare }: { front: Front | null; compare: boolean; onCompare: (on: boolean) => void }) {
  const { t, lang } = useI18n();
  const versions = front?.timeline ?? [];
  const plan = front?.plan;
  if (!versions.length) return <p className="muted">{t('timeline.empty')}</p>;

  const asOf = versions.find((v) => v.is_as_of);
  const current = versions.find((v) => v.is_current);
  const canCompare = !!(asOf && current && asOf.doc_id !== current.doc_id);
  const askedDate = plan && plan.intent === 'as_of' && plan.explicit_date ? plan.window[1].slice(0, 10) : null;
  // Where the asked date falls in the chain: after the last version dated on or before it.
  const markerAfter = askedDate ? versions.filter((v) => v.date <= askedDate).length - 1 : null;

  return (
    <div className="timeline-wrap">
      {canCompare && (
        <button className="button secondary small" onClick={() => onCompare(!compare)} aria-expanded={compare}>
          <Icon name="change" size={16} /> {compare ? t('timeline.hideCompare') : t('timeline.compare')}
        </button>
      )}
      {canCompare && compare && <Compare before={asOf!} after={current!} />}

      <ol className="timeline">
        {markerAfter === -1 && <AskedMarker date={askedDate!} />}
        {versions.map((v, i) => (
          <TimelineItem key={v.doc_id} version={v} last={i === versions.length - 1}>
            {markerAfter === i && <AskedMarker date={askedDate!} />}
          </TimelineItem>
        ))}
      </ol>
      <p className="muted small">{formatDate(versions[0].date, lang)} – {formatDate(versions[versions.length - 1].date, lang)}</p>
    </div>
  );
}

function TimelineItem({ version, last, children }: { version: Version; last: boolean; children?: React.ReactNode }) {
  const { t, lang } = useI18n();
  const status = version.is_current ? 'current' : version.is_as_of ? 'as-of' : 'superseded';
  return (
    <>
      <li className={`version is-${status} ${last ? 'is-last' : ''}`}>
        <span className="version-dot" aria-hidden />
        <div className="version-body">
          <div className="version-head">
            <time dateTime={version.date}>{formatDate(version.date, lang)}</time>
            {version.is_as_of && <span className="badge badge-asof">{t('timeline.asOf')}</span>}
            {version.is_current && <span className="badge badge-current">{t('timeline.current')}</span>}
            {status === 'superseded' && <span className="badge">{t('timeline.superseded')}</span>}
          </div>
          <strong className="version-subject">{version.subject || '—'}</strong>
          <span className="muted small" title={version.sender}>
            {t('evidence.from')}: {senderName(version.sender)}
          </span>
          <p className="version-excerpt">{version.excerpt}</p>
        </div>
      </li>
      {children}
    </>
  );
}

function AskedMarker({ date }: { date: string }) {
  const { t, lang } = useI18n();
  return (
    <li className="asked-marker" aria-label={t('timeline.asked', { date: formatDate(date, lang) })}>
      <span>{t('timeline.asked', { date: formatDate(date, lang) })}</span>
    </li>
  );
}

function Compare({ before, after }: { before: Source; after: Source }) {
  const { t, lang } = useI18n();
  const parts = diffWords(before.excerpt, after.excerpt);
  return (
    <figure className="compare">
      <figcaption>
        <strong>{t('timeline.diff.title', { from: formatDate(before.date, lang), to: formatDate(after.date, lang) })}</strong>
        <span className="muted small">{t('timeline.diff.note')}</span>
      </figcaption>
      <div className="diff-pair">
        <div className="diff-side">
          <span className="badge badge-asof">{formatDate(before.date, lang)}</span>
          <p className="diff">
            {parts.filter((p) => p.kind !== 'add').map((p, i) => (p.kind === 'del' ? <del key={i}>{p.text}</del> : <span key={i}>{p.text}</span>))}
          </p>
        </div>
        <div className="diff-side">
          <span className="badge badge-current">{formatDate(after.date, lang)}</span>
          <p className="diff">
            {parts.filter((p) => p.kind !== 'del').map((p, i) => (p.kind === 'add' ? <ins key={i}>{p.text}</ins> : <span key={i}>{p.text}</span>))}
          </p>
        </div>
      </div>
    </figure>
  );
}
