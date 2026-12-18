import { useEffect, useRef, useState } from 'react';
import type { Conversation } from '../conversations';
import { formatDate } from '../format';
import { useI18n } from '../i18n';
import { MAX_NAME, MAX_NOTE, type Project } from '../projects';
import { ConversationMenu, type ConversationActions } from './ConversationMenu';
import { Icon } from './Icon';

const localDay = (ms: number) => {
  const d = new Date(ms);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};

interface Props extends ConversationActions {
  project: Project;
  projects: Project[];
  conversations: Conversation[]; // this project's, newest first
  onOpen: (conversationId: string) => void;
  onNew: () => void;
  onUpdate: (change: { name?: string; note?: string }) => void;
  onDeleteProject: () => void;
}

/** One project in the stage: its name and note (both editable in place) and its conversations. */
export function ProjectView(p: Props) {
  const { t, lang } = useI18n();
  const [name, setName] = useState(p.project.name);
  const note = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = note.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [p.project.note]);

  const commitName = () => {
    if (name.trim()) p.onUpdate({ name });
    else setName(p.project.name);
  };

  return (
    <section className="project-view" aria-labelledby="project-name">
      <header className="view-head project-head">
        <span className="eyebrow project-eyebrow" title={t('project.local')}>
          <Icon name="folder" size={14} /> {t('project.label')}
        </span>
        <input
          id="project-name"
          className="project-name"
          value={name}
          maxLength={MAX_NAME}
          aria-label={t('project.name')}
          onChange={(e) => setName(e.target.value)}
          onBlur={commitName}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur();
            if (e.key === 'Escape') {
              setName(p.project.name);
              requestAnimationFrame(() => (e.target as HTMLInputElement).blur());
            }
          }}
        />
        <textarea
          ref={note}
          className="project-note"
          rows={1}
          value={p.project.note}
          maxLength={MAX_NOTE}
          placeholder={t('project.notePlaceholder')}
          aria-label={t('project.note')}
          onChange={(e) => p.onUpdate({ note: e.target.value })}
        />
      </header>

      <button className="button primary project-new" onClick={p.onNew}>
        <Icon name="plus" size={16} /> {t('project.newConversation')}
      </button>

      <div className="project-list">
        <h2 className="eyebrow">
          {t('project.conversations')} <span className="count">{p.conversations.length}</span>
        </h2>
        {p.conversations.length ? (
          <ul>
            {p.conversations.map((c) => (
              <li key={c.id}>
                <button className="project-conv" onClick={() => p.onOpen(c.id)}>
                  <span className="project-conv-title">{c.title}</span>
                  <span className="muted small">
                    {t('project.questions', { n: c.turns.length })} · <time>{formatDate(localDay(c.updated), lang)}</time>
                  </span>
                </button>
                <ConversationMenu
                  conversationId={c.id}
                  title={c.title}
                  projects={p.projects}
                  current={p.project}
                  onMove={p.onMove}
                  onMoveNew={p.onMoveNew}
                  onRemove={p.onRemove}
                  onDelete={p.onDelete}
                />
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted project-empty">{t('project.empty')}</p>
        )}
      </div>

      <div className="project-foot">
        <button className="link-button danger small" onClick={p.onDeleteProject}>
          <Icon name="trash" size={14} /> {t('project.delete')}
        </button>
      </div>
    </section>
  );
}
