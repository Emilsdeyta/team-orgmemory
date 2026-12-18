import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from './api';
import { AccessView } from './components/AccessView';
import { AskView } from './components/AskView';
import { Icon, type IconName } from './components/Icon';
import { SummaryView } from './components/SummaryView';
import { loadConversations, newId, saveConversations, type Conversation, type Turn } from './conversations';
import { formatDate } from './format';
import { I18nContext, translate, type Key, type Lang, type T } from './i18n';
import type { About, Persona } from './types';

type View = 'ask' | 'summary' | 'access';
type Theme = 'light' | 'dark';
type Ready = 'checking' | 'ready' | 'not-ready';
type InstallPromptEvent = Event & { prompt: () => Promise<void> };

const VIEWS: { id: View; icon: IconName; label: Key }[] = [
  { id: 'ask', icon: 'chat', label: 'nav.ask' },
  { id: 'summary', icon: 'summary', label: 'nav.summary' },
  { id: 'access', icon: 'shield', label: 'nav.access' },
];

function stored<V extends string>(key: string, allowed: readonly V[], fallback: V): V {
  try {
    const v = localStorage.getItem(key);
    return v && (allowed as readonly string[]).includes(v) ? (v as V) : fallback;
  } catch {
    return fallback;
  }
}

function remember(key: string, value: string | null) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    /* private mode */
  }
}

const startOfToday = () => new Date(new Date().toDateString()).getTime();

export function App() {
  // Deep links for the demo: /?q=<question>&persona=<id>&view=ask|summary|access
  const params = useMemo(() => new URLSearchParams(location.search), []);
  const [lang, setLang] = useState<Lang>(() => stored('om.lang', ['az', 'en'] as const, 'az'));
  const [theme, setTheme] = useState<Theme>(() =>
    stored('om.theme', ['light', 'dark'] as const, matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
  );
  const [view, setView] = useState<View>(() => {
    const v = params.get('view');
    return v === 'summary' || v === 'access' ? v : 'ask';
  });
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [personaId, setPersonaId] = useState<string>(() => params.get('persona') ?? localStorage.getItem('om.persona') ?? '');
  const [lens, setLens] = useState<string | null>(() => localStorage.getItem('om.lens'));
  const [about, setAbout] = useState<About | null>(null);
  const [ready, setReady] = useState<Ready>('checking');
  const [online, setOnline] = useState(navigator.onLine);
  const [installPrompt, setInstallPrompt] = useState<InstallPromptEvent | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>(loadConversations);
  const [activeId, setActiveId] = useState<string | null>(null);
  const activeRef = useRef<string | null>(null);
  const [askKey, setAskKey] = useState(0); // remounts the thread (and cancels its request) on switch
  const deepLink = useRef<string | null>(params.get('q'));

  const t: T = useCallback((key, vars) => translate(lang, key, vars), [lang]);
  const i18n = useMemo(() => ({ lang, t }), [lang, t]);

  useEffect(() => {
    document.documentElement.lang = lang;
    remember('om.lang', lang);
  }, [lang]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#10161f' : '#0f5c8c');
    remember('om.theme', theme);
  }, [theme]);

  useEffect(() => remember('om.lens', lens), [lens]);
  useEffect(() => saveConversations(conversations), [conversations]);

  useEffect(() => {
    const up = () => setOnline(true);
    const down = () => setOnline(false);
    const keep = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as InstallPromptEvent);
    };
    const installed = () => setInstallPrompt(null);
    addEventListener('online', up);
    addEventListener('offline', down);
    addEventListener('beforeinstallprompt', keep);
    addEventListener('appinstalled', installed);
    return () => {
      removeEventListener('online', up);
      removeEventListener('offline', down);
      removeEventListener('beforeinstallprompt', keep);
      removeEventListener('appinstalled', installed);
    };
  }, []);

  const checkReady = useCallback(() => {
    setReady('checking');
    api
      .ready()
      .then((r) => setReady(r.ready ? 'ready' : 'not-ready'))
      .catch(() => setReady('not-ready'));
  }, []);

  useEffect(() => {
    api.about().then(setAbout).catch(() => undefined);
    api
      .personas()
      .then((list) => {
        setPersonas(list);
        setPersonaId((current) => (list.some((p) => p.id === current) ? current : (list[0]?.id ?? '')));
      })
      .catch(() => undefined);
    checkReady();
  }, [checkReady]);

  const selectConversation = useCallback((id: string | null) => {
    activeRef.current = id;
    setActiveId(id);
    setAskKey((k) => k + 1);
    // A request cut off by the switch is shown as stopped, not as running forever.
    setConversations((all) =>
      all.map((c) => ({ ...c, turns: c.turns.map((x) => (x.finished === null ? { ...x, finished: Date.now() } : x)) })),
    );
    setView('ask');
    setDrawer(false);
  }, []);

  // Another persona reads other sources: start from an empty thread.
  useEffect(() => {
    if (!personaId) return;
    remember('om.persona', personaId);
    activeRef.current = null;
    setActiveId(null);
    setAskKey((k) => k + 1);
  }, [personaId]);

  const updateTurns = useCallback(
    (update: (turns: Turn[]) => Turn[]) => {
      let id = activeRef.current;
      if (!id) {
        id = newId();
        activeRef.current = id;
        setActiveId(id);
        const created: Conversation = { id, persona: personaId, title: '', updated: Date.now(), turns: [] };
        setConversations((all) => [created, ...all]);
      }
      const target = id;
      setConversations((all) =>
        all.map((c) => {
          if (c.id !== target) return c;
          const turns = update(c.turns);
          return { ...c, turns, updated: Date.now(), title: c.title || turns[0]?.question || '' };
        }),
      );
    },
    [personaId],
  );

  const deleteConversation = (id: string) => {
    setConversations((all) => all.filter((c) => c.id !== id));
    if (activeRef.current === id) selectConversation(null);
  };

  const clearHistory = () => {
    if (!confirm(t('side.clearConfirm'))) return;
    setConversations((all) => all.filter((c) => c.persona !== personaId));
    selectConversation(null);
  };

  const persona = personas.find((p) => p.id === personaId) ?? null;
  const corpusNow = about?.corpus_now ?? null;
  const mine = conversations.filter((c) => c.persona === personaId && c.turns.length).sort((a, b) => b.updated - a.updated);
  const today = startOfToday();
  const groups: { label: Key; items: Conversation[] }[] = [
    { label: 'side.today', items: mine.filter((c) => c.updated >= today) },
    { label: 'side.earlier', items: mine.filter((c) => c.updated < today) },
  ];
  const active = conversations.find((c) => c.id === activeId) ?? null;

  return (
    <I18nContext.Provider value={i18n}>
      <div className={`shell ${drawer ? 'drawer-open' : ''}`}>
        <a className="skip" href="#main">
          {t('top.skip')}
        </a>

        <aside className="sidebar" aria-label={t('side.menu')}>
          <div className="side-top">
            <div className="brand">
              <span className="brand-mark" aria-hidden>
                <Icon name="clock" size={17} />
              </span>
              <strong>OrgMemory</strong>
            </div>
            <button className="icon-button only-mobile" onClick={() => setDrawer(false)} aria-label={t('side.close')}>
              <Icon name="close" />
            </button>
          </div>

          <button className="new-chat" onClick={() => selectConversation(null)}>
            <Icon name="plus" size={16} /> {t('side.new')}
          </button>

          <nav className="side-nav" aria-label={t('side.menu')}>
            {VIEWS.map((v) => (
              <button
                key={v.id}
                aria-current={view === v.id ? 'page' : undefined}
                onClick={() => {
                  setView(v.id);
                  setDrawer(false);
                }}
              >
                <Icon name={v.icon} size={16} /> {t(v.label)}
              </button>
            ))}
          </nav>

          <div className="history">
            <div className="history-head">
              <h2 className="eyebrow" title={t('side.local')}>
                {t('side.history')}
              </h2>
              {mine.length > 0 && (
                <button className="icon-button ghost small-icon" onClick={clearHistory} aria-label={t('side.clear')} title={t('side.clear')}>
                  <Icon name="trash" size={14} />
                </button>
              )}
            </div>
            {!mine.length && <p className="muted small">{t('side.historyEmpty')}</p>}
            {groups.map(
              (g) =>
                g.items.length > 0 && (
                  <div key={g.label} className="history-group">
                    <span className="history-label">{t(g.label)}</span>
                    <ul>
                      {g.items.map((c) => (
                        <li key={c.id} className={c.id === activeId && view === 'ask' ? 'is-active' : ''}>
                          <button className="history-item" onClick={() => selectConversation(c.id)} title={c.title}>
                            {c.title}
                          </button>
                          <button className="history-delete" onClick={() => deleteConversation(c.id)} aria-label={t('side.delete')} title={t('side.delete')}>
                            <Icon name="trash" size={14} />
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                ),
            )}
          </div>

          <div className="side-foot">
            <div className="segmented-small" role="radiogroup" aria-label={t('side.language')}>
              <button role="radio" aria-checked={lang === 'az'} onClick={() => setLang('az')}>
                AZ
              </button>
              <button role="radio" aria-checked={lang === 'en'} onClick={() => setLang('en')}>
                EN
              </button>
            </div>
            <button
              className="icon-button"
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              aria-label={theme === 'dark' ? t('top.theme.light') : t('top.theme.dark')}
              title={theme === 'dark' ? t('top.theme.light') : t('top.theme.dark')}
            >
              <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
            </button>
            {installPrompt && (
              <button
                className="icon-button"
                onClick={async () => {
                  await installPrompt.prompt();
                  setInstallPrompt(null);
                }}
                aria-label={t('top.install')}
                title={t('top.install')}
              >
                <Icon name="plus" />
              </button>
            )}
          </div>
        </aside>

        <div className="scrim" onClick={() => setDrawer(false)} aria-hidden />

        <div className={`stage ${lens && view === 'ask' ? 'is-past' : ''}`}>
          <header className="mobile-bar">
            <button className="icon-button" onClick={() => setDrawer(true)} aria-label={t('side.menu')}>
              <Icon name="menu" />
            </button>
            <span className="mobile-title">{t(VIEWS.find((v) => v.id === view)!.label)}</span>
            <button className="icon-button" onClick={() => selectConversation(null)} aria-label={t('side.new')}>
              <Icon name="plus" />
            </button>
          </header>

          {lens && view === 'ask' && (
            <div className="past-pill" role="status">
              <Icon name="calendar" size={14} />
              <span>{t('past.viewing', { date: formatDate(lens, lang) })}</span>
              <button className="link-button small" onClick={() => setLens(null)}>
                {t('past.back')}
              </button>
            </div>
          )}

          {(!online || ready !== 'ready') && (
            <div className={`status-strip ${!online ? 'is-offline' : ''}`} role="status">
              {!online ? (
                <>
                  <Icon name="wifiOff" /> {t('top.offline')}
                </>
              ) : ready === 'checking' ? (
                <>
                  <span className="spinner" aria-hidden /> {t('top.loading')}
                </>
              ) : (
                <>
                  <Icon name="alert" /> {t('top.notReady')}
                  <button className="link-button" onClick={checkReady}>
                    {t('top.retry')}
                  </button>
                </>
              )}
            </div>
          )}

          <main id="main" className="main">
            <div hidden={view !== 'ask'} className="view-ask">
              <AskView
                key={askKey}
                persona={persona}
                personas={personas}
                onPersona={setPersonaId}
                corpusNow={corpusNow}
                lens={lens}
                onLens={setLens}
                initialQuestion={deepLink.current}
                onInitialAsked={() => (deepLink.current = null)}
                turns={active?.turns ?? []}
                updateTurns={updateTurns}
              />
            </div>
            <div hidden={view !== 'summary'}>
              <SummaryView persona={persona} />
            </div>
            <div hidden={view !== 'access'}>
              <AccessView personas={personas} lens={lens} />
            </div>
          </main>
        </div>
      </div>
    </I18nContext.Provider>
  );
}
