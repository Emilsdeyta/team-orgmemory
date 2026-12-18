import { useEffect, useMemo, useRef, useState } from 'react';
import type { Conversation } from '../conversations';
import { useI18n, type Key } from '../i18n';
import { projectOf, type Project } from '../projects';
import { searchConversations } from '../search';
import { ConversationMenu, type ConversationActions } from './ConversationMenu';
import { Icon } from './Icon';

const PROJECTS_OPEN = 'om.projects.open';
const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const startOfToday = () => new Date(new Date().toDateString()).getTime();

interface Props extends ConversationActions {
  conversations: Conversation[]; // the persona's, newest first, including those in projects
  projects: Project[]; // the persona's
  activeId: string | null; // open conversation, when the ask view is shown
  activeProject: string | null; // project shown in the stage or holding the open conversation
  onOpen: (id: string) => void;
  onOpenProject: (id: string) => void;
  onNewProject: () => void;
  onClear: () => void;
  onReveal: () => void; // opens the mobile drawer before the search field takes focus
}

/** The scrolling part of the sidebar: search, projects, and the history grouped by day. */
export function History(p: Props) {
  const { t } = useI18n();
  const [query, setQuery] = useState('');
  const [projectsOpen, setProjectsOpen] = useState(() => localStorage.getItem(PROJECTS_OPEN) !== '0');
  const input = useRef<HTMLInputElement>(null);
  const { onReveal } = p;

  useEffect(() => {
    try {
      localStorage.setItem(PROJECTS_OPEN, projectsOpen ? '1' : '0');
    } catch {
      /* private mode */
    }
  }, [projectsOpen]);

  // Ctrl+K / Cmd+K jumps to the search field from anywhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        onReveal();
        requestAnimationFrame(() => {
          input.current?.focus();
          input.current?.select();
        });
      }
    };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, [onReveal]);

  const searching = query.trim().length > 0;
  const hits = useMemo(() => (searching ? searchConversations(p.conversations, query) : []), [searching, p.conversations, query]);
  const filed = useMemo(() => new Set(p.projects.flatMap((x) => x.conversations)), [p.projects]);
  const loose = p.conversations.filter((c) => !filed.has(c.id));
  const known = useMemo(() => new Set(p.conversations.map((c) => c.id)), [p.conversations]);
  const today = startOfToday();
  const groups: { label: Key; items: Conversation[] }[] = [
    { label: 'side.today', items: loose.filter((c) => c.updated >= today) },
    { label: 'side.earlier', items: loose.filter((c) => c.updated < today) },
  ];

  const row = (c: Conversation, sub: React.ReactNode = null) => (
    <li key={c.id} className={c.id === p.activeId ? 'is-active' : ''}>
      <button className="history-item" onClick={() => p.onOpen(c.id)} title={c.title} aria-current={c.id === p.activeId ? 'true' : undefined}>
        <span className="history-title">{c.title}</span>
        {sub && <span className="history-sub">{sub}</span>}
      </button>
      <ConversationMenu
        conversationId={c.id}
        title={c.title}
        projects={p.projects}
        current={projectOf(p.projects, c.id)}
        onMove={p.onMove}
        onMoveNew={p.onMoveNew}
        onRemove={p.onRemove}
        onDelete={p.onDelete}
      />
    </li>
  );

  return (
    <div className="history">
      <div className="side-search" role="search">
        <div className="search-field">
          <Icon name="search" size={15} />
          <input
            ref={input}
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key !== 'Escape') return;
              e.preventDefault();
              if (query) setQuery('');
              else e.currentTarget.blur();
            }}
            placeholder={t('side.search')}
            aria-label={t('side.search')}
            enterKeyHint="search"
            autoComplete="off"
            spellCheck={false}
          />
          {query ? (
            <button
              className="search-clear"
              onClick={() => {
                setQuery('');
                input.current?.focus();
              }}
              aria-label={t('side.searchClear')}
              title={t('side.searchClear')}
            >
              <Icon name="close" size={13} />
            </button>
          ) : (
            <kbd className="search-kbd" aria-hidden>
              {isMac ? '⌘K' : 'Ctrl K'}
            </kbd>
          )}
        </div>
      </div>

      {searching ? (
        <div className="history-group">
          <span className="history-label" role="status">
            {t('side.searchResults')} · {hits.length}
          </span>
          {hits.length ? (
            <ul>
              {hits.map(({ conversation: c, question }) => {
                const project = projectOf(p.projects, c.id);
                const sub = question ?? (project && (
                  <>
                    <Icon name="folder" size={12} /> {project.name}
                  </>
                ));
                return row(c, sub);
              })}
            </ul>
          ) : (
            <p className="muted small history-note">{t('side.searchEmpty', { q: query.trim() })}</p>
          )}
        </div>
      ) : (
        <>
          <div className="history-group">
            <div className="history-head">
              <button
                className="group-toggle"
                onClick={() => setProjectsOpen(!projectsOpen)}
                aria-expanded={projectsOpen}
                aria-controls="side-projects"
              >
                {t('side.projects')} <Icon name="chevron" size={14} />
              </button>
              <button className="icon-button ghost small-icon" onClick={p.onNewProject} aria-label={t('side.projectNew')} title={t('side.projectNew')}>
                <Icon name="plus" size={14} />
              </button>
            </div>
            <div id="side-projects" hidden={!projectsOpen}>
              {p.projects.length ? (
                <ul>
                  {p.projects.map((x) => (
                    <li key={x.id} className={x.id === p.activeProject ? 'is-active' : ''}>
                      <button
                        className="history-item project-item"
                        onClick={() => p.onOpenProject(x.id)}
                        title={x.note || x.name}
                        aria-current={x.id === p.activeProject ? 'true' : undefined}
                      >
                        <Icon name="folder" size={15} />
                        <span className="history-title">{x.name}</span>
                        <span className="project-count">{x.conversations.filter((id) => known.has(id)).length}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted small history-note">{t('side.projectsEmpty')}</p>
              )}
            </div>
          </div>

          <div className="history-group">
            <div className="history-head">
              <h2 className="eyebrow" title={t('side.local')}>
                {t('side.history')}
              </h2>
              {loose.length > 0 && (
                <button className="icon-button ghost small-icon" onClick={p.onClear} aria-label={t('side.clear')} title={t('side.clear')}>
                  <Icon name="trash" size={14} />
                </button>
              )}
            </div>
            {!loose.length && <p className="muted small history-note">{t('side.historyEmpty')}</p>}
            {groups.map(
              (g) =>
                g.items.length > 0 && (
                  <div key={g.label}>
                    <span className="history-label">{t(g.label)}</span>
                    <ul>{g.items.map((c) => row(c))}</ul>
                  </div>
                ),
            )}
          </div>
        </>
      )}
    </div>
  );
}
