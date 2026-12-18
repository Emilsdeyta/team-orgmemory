import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../i18n';
import type { Project } from '../projects';
import { Icon } from './Icon';

export interface ConversationActions {
  onMove: (conversationId: string, projectId: string) => void;
  onMoveNew: (conversationId: string) => void;
  onRemove: (conversationId: string) => void;
  onDelete: (conversationId: string) => void;
}

interface Props extends ConversationActions {
  conversationId: string;
  title: string;
  projects: Project[]; // the persona's projects
  current: Project | null;
}

type Page = 'main' | 'move';

/**
 * The "…" menu of one conversation. It is rendered into <body> with fixed coordinates, so the
 * scrolling history list never clips it, and it works with the keyboard like a native menu:
 * arrows move, Esc closes and returns focus, a click outside closes.
 */
export function ConversationMenu({ conversationId, title, projects, current, onMove, onMoveNew, onRemove, onDelete }: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState<Page>('main');
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const targets = projects.filter((p) => p.id !== current?.id);

  const close = useCallback((refocus: boolean) => {
    setOpen(false);
    setPage('main');
    if (refocus) trigger.current?.focus();
  }, []);

  useLayoutEffect(() => {
    if (!open || !trigger.current || !menu.current) return;
    // Placed before paint: under the button, or above it when the viewport ends first.
    const el = menu.current;
    const r = trigger.current.getBoundingClientRect();
    const below = r.bottom + 4;
    const top = below + el.offsetHeight > innerHeight - 8 ? Math.max(8, r.top - el.offsetHeight - 4) : below;
    el.style.top = `${top}px`;
    el.style.left = `${Math.min(Math.max(8, r.right - el.offsetWidth), innerWidth - el.offsetWidth - 8)}px`;
    el.querySelector<HTMLElement>('[role="menuitem"]')?.focus();
  }, [open, page]);

  useEffect(() => {
    if (!open) return;
    const outside = (e: Event) => {
      const node = e.target as Node;
      if (!menu.current?.contains(node) && !trigger.current?.contains(node)) close(false);
    };
    const dismiss = () => close(false);
    addEventListener('pointerdown', outside, true);
    addEventListener('scroll', outside, true);
    addEventListener('resize', dismiss);
    return () => {
      removeEventListener('pointerdown', outside, true);
      removeEventListener('scroll', outside, true);
      removeEventListener('resize', dismiss);
    };
  }, [open, close]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    const items = [...(menu.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [])];
    const at = items.indexOf(document.activeElement as HTMLElement);
    const focus = (i: number) => items[(i + items.length) % items.length]?.focus();
    if (e.key === 'ArrowDown') focus(at + 1);
    else if (e.key === 'ArrowUp') focus(at - 1);
    else if (e.key === 'Home') focus(0);
    else if (e.key === 'End') focus(items.length - 1);
    else if (e.key === 'Escape' || (e.key === 'ArrowLeft' && page === 'move')) {
      if (page === 'move') setPage('main');
      else close(true);
    } else if (e.key === 'Tab') {
      close(false);
      return;
    } else return;
    e.preventDefault();
    e.stopPropagation();
  };

  const run = (action: () => void) => () => {
    close(false);
    action();
  };

  return (
    <>
      <button
        ref={trigger}
        className="history-more"
        onClick={() => (open ? close(false) : setOpen(true))}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`${t('side.more')}: ${title}`}
        title={t('side.more')}
      >
        <Icon name="more" size={16} />
      </button>
      {open &&
        createPortal(
          <div
            ref={menu}
            className="menu"
            role="menu"
            aria-label={t('side.more')}
            onKeyDown={onKeyDown}
          >
            {page === 'main' ? (
              <>
                <button role="menuitem" className="menu-item" aria-haspopup="menu" onClick={() => setPage('move')}>
                  <Icon name="folder" size={15} /> <span className="menu-label">{t('menu.move')}</span>
                  <Icon name="next" size={14} />
                </button>
                {current && (
                  <button role="menuitem" className="menu-item" onClick={run(() => onRemove(conversationId))}>
                    <Icon name="unfile" size={15} /> <span className="menu-label">{t('menu.remove')}</span>
                  </button>
                )}
                <div role="separator" className="menu-sep" />
                <button role="menuitem" className="menu-item is-danger" onClick={run(() => onDelete(conversationId))}>
                  <Icon name="trash" size={15} /> <span className="menu-label">{t('menu.delete')}</span>
                </button>
              </>
            ) : (
              <>
                <button role="menuitem" className="menu-item menu-back" onClick={() => setPage('main')} aria-label={t('menu.back')}>
                  <Icon name="back" size={15} /> <span className="menu-label">{t('menu.move')}</span>
                </button>
                <div role="separator" className="menu-sep" />
                {targets.map((p) => (
                  <button key={p.id} role="menuitem" className="menu-item" onClick={run(() => onMove(conversationId, p.id))}>
                    <Icon name="folder" size={15} /> <span className="menu-label">{p.name}</span>
                  </button>
                ))}
                <button role="menuitem" className="menu-item" onClick={run(() => onMoveNew(conversationId))}>
                  <Icon name="plus" size={15} /> <span className="menu-label">{t('menu.moveNew')}</span>
                </button>
              </>
            )}
          </div>,
          document.body,
        )}
    </>
  );
}
