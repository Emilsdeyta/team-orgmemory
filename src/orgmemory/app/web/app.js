(() => {
  'use strict';

  const PERSONA_KEY = 'orgmemory.persona';
  const state = {
    personas: [],
    persona: null,
    scope: 'all',
    requestSeq: 0,
    timelineSeq: 0,
    summarizeSeq: 0,
    lastTimeline: [],
    lastTimelineQuestion: '',
    sourceElements: new Map(),
    sourceNumbering: new Map(),
    sourceCounter: 0,
    orderedSourceDocs: [],
  };

  const $ = (selector) => document.querySelector(selector);

  function clearNode(node) {
    if (node) node.replaceChildren();
  }

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function formatDate(value) {
    if (!value) return '—';
    const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(value));
    if (!match) return String(value);
    const date = new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])));
    try {
      return new Intl.DateTimeFormat('az-AZ', {
        day: 'numeric',
        month: 'long',
        year: 'numeric',
        timeZone: 'UTC',
      }).format(date);
    } catch {
      return `${match[3]}.${match[2]}.${match[1]}`;
    }
  }

  function personaLabel(persona) {
    if (!persona) return '';
    if (persona.alias && persona.alias !== persona.id) return `${persona.alias} · ${persona.id}`;
    return persona.id;
  }

  async function apiRequest(path, options = {}) {
    const headers = { Accept: 'application/json' };
    if (options.body !== undefined) headers['Content-Type'] = 'application/json';
    if (state.persona && path !== '/personas') headers['X-Persona'] = state.persona.id;

    const response = await fetch(path, {
      method: options.method || 'GET',
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      cache: 'no-store',
    });

    let payload = null;
    const text = await response.text();
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }
    }

    if (!response.ok) {
      const error = new Error((payload && payload.detail) || `HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  function requestErrorText(error, fallback) {
    if (error && error.status === 401) return 'Persona tanınmadı. Başqa persona seçin.';
    if (error && error.status === 503) return 'Xidmət hazırda əlçatan deyil. Yenidən cəhd edin.';
    return fallback;
  }

  function showBanner(element, message) {
    if (!element) return;
    element.textContent = message;
    element.hidden = !message;
  }

  function updateScopeBanner(scope) {
    state.scope = scope === 'accessible' ? 'accessible' : 'all';
    const banner = $('#accessible-banner');
    if (banner) banner.hidden = state.scope !== 'accessible';
  }

  function setBusy(kind, busy) {
    const config = {
      ask: ['#ask-submit', 'Göndər', 'Göndərilir…'],
      timeline: ['#timeline-submit', 'Göstər', 'Göstərilir…'],
      summarize: ['#summarize-submit', 'Xülasə et', 'Hazırlanır…'],
    };
    const entry = config[kind];
    if (!entry) return;
    const button = $(entry[0]);
    if (!button) return;
    button.disabled = busy;
    button.textContent = busy ? entry[2] : entry[1];
  }

  function timelineFromResponse(body) {
    const raw = body && Array.isArray(body.timeline) ? body.timeline.slice() : [];
    if (raw.length) return raw.slice().sort((a, b) => String(a.date || '').localeCompare(String(b.date || '')));

    const resolution = body && body.resolution ? body.resolution : {};
    const entries = [];
    const seen = new Set();
    const add = (source, flags) => {
      if (!source || !source.doc_id || seen.has(source.doc_id)) return;
      seen.add(source.doc_id);
      entries.push({
        ...source,
        is_as_of: Boolean(flags.as_of),
        is_current: Boolean(flags.current),
      });
    };
    const same = resolution.as_of && resolution.current &&
      resolution.as_of.doc_id === resolution.current.doc_id;
    add(resolution.as_of, { as_of: true, current: Boolean(same) });
    add(resolution.current, { as_of: Boolean(same), current: true });
    return entries.sort((a, b) => String(a.date || '').localeCompare(String(b.date || '')));
  }

  function makePill(text, className, flag) {
    const pill = make('span', `pill ${className}`, text);
    if (flag) pill.dataset.flag = flag;
    return pill;
  }

  function renderVersions(container, timeline, emptyText) {
    clearNode(container);
    const items = Array.isArray(timeline) ? timeline : [];
    if (!items.length) {
      container.appendChild(make('p', 'empty-inline', emptyText || 'Məlumat tapılmadı.'));
      return;
    }

    for (const version of items) {
      const item = make('article', 'version-item');
      if (version.is_as_of) item.classList.add('as-of');
      if (version.is_current) item.classList.add('current');
      item.dataset.docId = version.doc_id || '';

      const top = make('div', 'version-top');
      top.appendChild(make('span', 'version-date', formatDate(version.date)));

      const pills = make('div', 'pills');
      if (version.is_as_of) pills.appendChild(makePill('Sorğu anı (as_of)', 'as-of', 'is_as_of'));
      if (version.is_current) pills.appendChild(makePill('Cari (current)', 'current', 'is_current'));
      top.appendChild(pills);

      item.appendChild(top);
      item.appendChild(make('p', 'version-subject', version.subject || '(mövzu yoxdur)'));
      const meta = `${version.sender || '—'} · ${version.doc_id || ''}`;
      item.appendChild(make('p', 'version-meta', meta));
      container.appendChild(item);
    }
  }

  function renderPreliminary(body) {
    const timeline = timelineFromResponse(body);
    const section = $('#prelim-section');
    const list = $('#prelim-list');
    if (!section || !list) return;
    section.hidden = false;
    renderVersions(list, timeline, 'İlkin versiya tapılmadı.');
  }

  function setTimeline(timeline, question) {
    const sorted = Array.isArray(timeline)
      ? timeline.slice().sort((a, b) => String(a.date || '').localeCompare(String(b.date || '')))
      : [];
    state.lastTimeline = sorted;
    state.lastTimelineQuestion = question || '';

    const context = $('#timeline-context');
    if (context) {
      context.hidden = !state.lastTimelineQuestion;
      context.textContent = state.lastTimelineQuestion ? `Sual: ${state.lastTimelineQuestion}` : '';
    }
    renderVersions($('#timeline-list'), sorted, 'Məlumat tapılmadı.');
  }

  function resetSourceState() {
    state.sourceElements = new Map();
    state.sourceNumbering = new Map();
    state.sourceCounter = 0;
    state.orderedSourceDocs = [];
  }

  function resetAllResults() {
    state.requestSeq += 1;
    state.timelineSeq += 1;
    state.summarizeSeq += 1;
    setBusy('ask', false);
    setBusy('timeline', false);
    setBusy('summarize', false);

    const askResult = $('#ask-result');
    if (askResult) askResult.hidden = true;
    for (const id of [
      '#prelim-section',
      '#answer-section',
      '#sources-section',
      '#not-found-section',
      '#changed-banner',
    ]) {
      const node = $(id);
      if (node) node.hidden = true;
    }
    clearNode($('#prelim-list'));
    clearNode($('#answer-text'));
    clearNode($('#sources-list'));

    for (const id of ['#ask-status', '#timeline-status', '#summarize-status']) {
      const node = $(id);
      if (node) node.textContent = '';
    }
    for (const id of ['#ask-error', '#timeline-error', '#summarize-error', '#global-error']) {
      const node = $(id);
      if (node) {
        node.hidden = true;
        node.textContent = '';
      }
    }

    resetSourceState();
    state.lastTimeline = [];
    state.lastTimelineQuestion = '';
    const context = $('#timeline-context');
    if (context) {
      context.hidden = true;
      context.textContent = '';
    }
    renderVersions($('#timeline-list'), [], 'Zaman xəttini görmək üçün sual yazın.');

    const summaryResult = $('#summarize-result');
    if (summaryResult) summaryResult.hidden = true;
    clearNode($('#summary-list'));
    clearNode($('#decisions-list'));
    clearNode($('#tasks-list'));
  }

  function selectPersona(persona, options = {}) {
    const { reset = true } = options;
    state.persona = persona || null;
    if (state.persona) {
      try {
        localStorage.setItem(PERSONA_KEY, state.persona.id);
      } catch {
        // Storage can be unavailable in private browsing; the selector still works.
      }
      updateScopeBanner(state.persona.scope);
    } else {
      updateScopeBanner('all');
    }
    if (reset) resetAllResults();
  }

  async function loadPersonas() {
    const select = $('#persona-select');
    try {
      const personas = await apiRequest('/personas');
      state.personas = Array.isArray(personas) ? personas : [];
      clearNode(select);
      if (!state.personas.length) {
        select.appendChild(make('option', '', 'Persona tapılmadı'));
        select.disabled = true;
        showBanner($('#global-error'), 'Persona siyahısı boşdur.');
        return;
      }
      for (const persona of state.personas) {
        const option = document.createElement('option');
        option.value = persona.id;
        option.textContent = personaLabel(persona);
        select.appendChild(option);
      }
      let saved = null;
      try {
        saved = localStorage.getItem(PERSONA_KEY);
      } catch {
        saved = null;
      }
      const initial = state.personas.find((p) => p.id === saved) ||
        state.personas.find((p) => p.id === 'ceo') ||
        state.personas[0];
      select.value = initial.id;
      select.disabled = false;
      selectPersona(initial, { reset: false });
    } catch (error) {
      clearNode(select);
      select.appendChild(make('option', '', 'Xəta'));
      select.disabled = true;
      showBanner($('#global-error'), requestErrorText(error, 'Personal seçicisi yüklənmədi.'));
    }
  }

  function registerSource(docId, sourceById) {
    if (!docId) return 0;
    if (!state.sourceNumbering.has(docId)) {
      if (!sourceById.has(docId)) {
        sourceById.set(docId, { doc_id: docId, date: '', sender: '', subject: '' });
      }
      state.sourceCounter += 1;
      state.sourceNumbering.set(docId, state.sourceCounter);
      state.orderedSourceDocs.push(docId);
    }
    return state.sourceNumbering.get(docId);
  }

  function openSourceCard(docId) {
    const card = state.sourceElements.get(docId);
    if (!card) return;
    card.open = true;
    card.classList.add('highlight');
    if (typeof card.scrollIntoView === 'function') {
      card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    const summary = card.querySelector('summary');
    if (summary && typeof summary.focus === 'function') {
      summary.focus({ preventScroll: true });
    }
    window.setTimeout(() => card.classList.remove('highlight'), 1600);
  }

  function makeCitationButton(number, docId) {
    const button = make('button', 'cite', `[${number}]`);
    button.type = 'button';
    button.dataset.docId = docId;
    button.title = docId;
    button.setAttribute('aria-label', `Mənbə [${number}]: ${docId}`);
    button.addEventListener('click', () => openSourceCard(docId));
    return button;
  }

  function renderSources(answer, sourceById) {
    const container = $('#sources-list');
    const section = $('#sources-section');
    clearNode(container);
    state.sourceElements = new Map();

    if (!state.orderedSourceDocs.length) {
      section.hidden = true;
      return;
    }

    const resolution = answer.resolution || {};
    const asOfId = resolution.as_of ? resolution.as_of.doc_id : null;
    const currentId = resolution.current ? resolution.current.doc_id : null;

    for (const docId of state.orderedSourceDocs) {
      const source = sourceById.get(docId) || { doc_id: docId };
      const number = state.sourceNumbering.get(docId);
      const details = make('details', 'source-card');
      details.dataset.docId = docId;

      const summary = document.createElement('summary');
      summary.appendChild(make('span', 'source-num', `[${number}]`));

      const main = make('div', 'source-summary-main');
      const titleRow = make('div', 'source-title-row');
      titleRow.appendChild(make('span', 'source-subject', source.subject || '(mövzu yoxdur)'));
      const pills = make('div', 'pills');
      if (currentId === docId) pills.appendChild(makePill('cari', 'current', 'is_current'));
      if (asOfId === docId && resolution.changed === true && currentId !== docId) {
        pills.appendChild(makePill('əvəz olunub', 'stale', 'is_as_of'));
      }
      if (pills.childNodes.length) titleRow.appendChild(pills);
      main.appendChild(titleRow);

      const metaText = `${formatDate(source.date)} · ${source.sender || '—'}`;
      const meta = make('p', 'source-meta');
      meta.appendChild(document.createTextNode(`${metaText} · `));
      meta.appendChild(make('span', 'doc-id', docId));
      main.appendChild(meta);
      summary.appendChild(main);
      summary.appendChild(make('span', 'source-chevron', '▾'));
      details.appendChild(summary);

      const detail = make('div', 'source-detail');
      const dl = document.createElement('dl');
      const pairs = [
        ['Tarix', formatDate(source.date)],
        ['Göndərən', source.sender || '—'],
        ['Mövzu', source.subject || '—'],
      ];
      for (const [label, value] of pairs) {
        dl.appendChild(make('dt', '', label));
        dl.appendChild(make('dd', '', value));
      }
      dl.appendChild(make('dt', '', 'doc_id'));
      const dd = document.createElement('dd');
      const link = make('button', 'doc-link', docId);
      link.type = 'button';
      link.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        openSourceCard(docId);
      });
      dd.appendChild(link);
      dl.appendChild(dd);
      detail.appendChild(dl);
      details.appendChild(detail);

      container.appendChild(details);
      state.sourceElements.set(docId, details);
    }
    section.hidden = false;
  }

  function renderAnswer(answer, question) {
    const result = $('#ask-result');
    const notFound = $('#not-found-section');
    const answerSection = $('#answer-section');
    const sourcesSection = $('#sources-section');
    const prelimSection = $('#prelim-section');
    const changedBanner = $('#changed-banner');

    result.hidden = false;
    resetSourceState();

    if (!answer || answer.found === false) {
      prelimSection.hidden = true;
      notFound.hidden = false;
      answerSection.hidden = true;
      sourcesSection.hidden = true;
      changedBanner.hidden = true;
      clearNode($('#prelim-list'));
      clearNode($('#answer-text'));
      clearNode($('#sources-list'));
      setTimeline([], question);
      return;
    }

    notFound.hidden = true;
    if (prelimSection.hidden || !$('#prelim-list').querySelector('.version-item')) {
      renderPreliminary(answer);
    }

    const sourceById = new Map();
    const addSource = (source) => {
      if (source && source.doc_id && !sourceById.has(source.doc_id)) {
        sourceById.set(source.doc_id, source);
      }
    };
    for (const source of answer.sources || []) addSource(source);
    for (const version of answer.timeline || []) addSource(version);
    if (answer.resolution) {
      addSource(answer.resolution.as_of);
      addSource(answer.resolution.current);
    }
    for (const source of answer.sources || []) {
      if (source && source.doc_id) registerSource(source.doc_id, sourceById);
    }

    const answerText = $('#answer-text');
    clearNode(answerText);
    const sentences = Array.isArray(answer.sentences) ? answer.sentences : [];
    if (!sentences.length) {
      answerText.appendChild(make('p', 'empty-inline', 'Məlumat tapılmadı.'));
    } else {
      for (const sentence of sentences) {
        const p = make('p', 'answer-sentence');
        const text = typeof sentence.text === 'string' ? sentence.text : '';
        const sourceIds = Array.isArray(sentence.sources) ? sentence.sources : [];
        p.appendChild(document.createTextNode(sourceIds.length ? `${text} ` : text));
        const seen = new Set();
        for (const docId of sourceIds) {
          if (!docId || seen.has(docId)) continue;
          seen.add(docId);
          const number = registerSource(docId, sourceById);
          p.appendChild(makeCitationButton(number, docId));
        }
        answerText.appendChild(p);
      }
    }

    const changed = Boolean(answer.resolution && answer.resolution.changed === true);
    changedBanner.hidden = !changed;
    answerSection.hidden = false;
    renderSources(answer, sourceById);
    setTimeline(timelineFromResponse(answer), question);
  }

  async function handleAskSubmit(event) {
    event.preventDefault();
    const input = $('#ask-input');
    const question = input.value.trim();
    const errorBox = $('#ask-error');
    if (!question) {
      showBanner(errorBox, 'Sual yazın.');
      input.focus();
      return;
    }
    if (!state.persona) {
      showBanner(errorBox, 'Əvvəlcə persona seçin.');
      return;
    }

    const seq = ++state.requestSeq;
    showBanner(errorBox, '');
    clearNode($('#prelim-list'));
    clearNode($('#answer-text'));
    clearNode($('#sources-list'));
    for (const id of ['#prelim-section', '#answer-section', '#sources-section', '#not-found-section']) {
      const node = $(id);
      if (node) node.hidden = true;
    }
    const changedBanner = $('#changed-banner');
    if (changedBanner) changedBanner.hidden = true;
    const askResult = $('#ask-result');
    if (askResult) askResult.hidden = true;
    resetSourceState();
    setBusy('ask', true);
    const status = $('#ask-status');
    status.textContent = 'Mənbələr hazırlanır…';

    let answerFinished = false;
    let answerFound = null;

    const timelinePromise = apiRequest('/timeline', {
      method: 'POST',
      body: { question },
    });
    const askPromise = apiRequest('/ask', {
      method: 'POST',
      body: { question },
    });

    timelinePromise.then((timelineBody) => {
      if (seq !== state.requestSeq) return;
      if (answerFinished && answerFound === false) return;
      if (timelineBody && timelineBody.scope) updateScopeBanner(timelineBody.scope);
      renderPreliminary(timelineBody);
      if (askResult) askResult.hidden = false;
      if (!answerFinished) status.textContent = 'Cavab hazırlanır…';
    }).catch(() => {
      // The slower /ask response still fills the preview from its own timeline.
    });

    try {
      const answer = await askPromise;
      answerFinished = true;
      if (seq !== state.requestSeq) return;
      answerFound = answer && answer.found !== false;
      if (answer && answer.scope) updateScopeBanner(answer.scope);
      renderAnswer(answer, question);
      status.textContent = '';
    } catch (error) {
      answerFinished = true;
      if (seq !== state.requestSeq) return;
      status.textContent = '';
      showBanner(errorBox, requestErrorText(error, 'Cavab alınmadı. Yenidən cəhd edin.'));
    } finally {
      if (seq === state.requestSeq) setBusy('ask', false);
    }
  }

  async function handleTimelineSubmit(event) {
    event.preventDefault();
    const input = $('#timeline-input');
    const question = input.value.trim();
    const errorBox = $('#timeline-error');
    if (!question) {
      showBanner(errorBox, 'Sual yazın.');
      input.focus();
      return;
    }
    if (!state.persona) {
      showBanner(errorBox, 'Əvvəlcə persona seçin.');
      return;
    }

    const seq = ++state.timelineSeq;
    showBanner(errorBox, '');
    setBusy('timeline', true);
    const status = $('#timeline-status');
    status.textContent = 'Zaman xətti hazırlanır…';

    try {
      const body = await apiRequest('/timeline', {
        method: 'POST',
        body: { question },
      });
      if (seq !== state.timelineSeq) return;
      if (body && body.scope) updateScopeBanner(body.scope);
      const timeline = timelineFromResponse(body);
      setTimeline(timeline, question);
      status.textContent = timeline.length ? '' : 'Məlumat tapılmadı';
    } catch (error) {
      if (seq !== state.timelineSeq) return;
      status.textContent = '';
      showBanner(errorBox, requestErrorText(error, 'Zaman xətti alınmadı. Yenidən cəhd edin.'));
    } finally {
      if (seq === state.timelineSeq) setBusy('timeline', false);
    }
  }

  function renderSummarizeResult(body) {
    const result = $('#summarize-result');
    const heading = $('#summarize-heading');
    const meta = $('#summarize-meta');
    const summaryList = $('#summary-list');
    const decisionsList = $('#decisions-list');
    const tasksList = $('#tasks-list');

    clearNode(summaryList);
    clearNode(decisionsList);
    clearNode(tasksList);

    heading.textContent = body.title ? `Xülasə: ${body.title}` : 'Xülasə';
    const partCount = typeof body.parts === 'number' ? body.parts : 0;
    meta.textContent = partCount ? `${partCount} hissə` : '';

    const summary = Array.isArray(body.summary) ? body.summary : [];
    if (!summary.length) {
      summaryList.appendChild(make('p', '', 'Məlumat tapılmadı.'));
    } else {
      for (const sentence of summary) {
        const p = make('p', sentence && sentence.supported === false ? 'unsupported' : '');
        p.appendChild(document.createTextNode((sentence && sentence.text) || ''));
        if (sentence && sentence.supported === false) {
          p.appendChild(makePill('Dəstəklənməyib', 'unsupported', 'unsupported'));
        }
        summaryList.appendChild(p);
      }
    }

    const fillList = (list, items, emptyText) => {
      const values = Array.isArray(items) ? items : [];
      if (!values.length) {
        list.appendChild(make('li', 'empty-item', emptyText));
        return;
      }
      for (const item of values) list.appendChild(make('li', '', String(item)));
    };
    fillList(decisionsList, body.decisions, 'Qərar tapılmadı.');
    fillList(tasksList, body.tasks, 'Tapşırıq tapılmadı.');
    result.hidden = false;
  }

  async function handleSummarizeSubmit(event) {
    event.preventDefault();
    const titleInput = $('#summarize-title');
    const textInput = $('#summarize-text');
    const errorBox = $('#summarize-error');
    const text = textInput.value.trim();
    if (!text) {
      showBanner(errorBox, 'Mətn yapışdırın.');
      textInput.focus();
      return;
    }
    if (!state.persona) {
      showBanner(errorBox, 'Əvvəlcə persona seçin.');
      return;
    }

    const seq = ++state.summarizeSeq;
    showBanner(errorBox, '');
    setBusy('summarize', true);
    const status = $('#summarize-status');
    status.textContent = 'Xülasə hazırlanır…';

    try {
      const body = await apiRequest('/summarize', {
        method: 'POST',
        body: { text, title: titleInput.value.trim() },
      });
      if (seq !== state.summarizeSeq) return;
      renderSummarizeResult(body || {});
      status.textContent = '';
    } catch (error) {
      if (seq !== state.summarizeSeq) return;
      status.textContent = '';
      const message = error && error.status === 503
        ? 'Xülasə modeli hazırda əlçatan deyil.'
        : requestErrorText(error, 'Xülasə alınmadı. Yenidən cəhd edin.');
      showBanner(errorBox, message);
    } finally {
      if (seq === state.summarizeSeq) setBusy('summarize', false);
    }
  }

  function activateTab(name) {
    const buttons = document.querySelectorAll('.tab-btn');
    const views = document.querySelectorAll('.view');
    for (const button of buttons) {
      const isActive = button.dataset.tab === name;
      button.classList.toggle('active', isActive);
      button.setAttribute('aria-selected', String(isActive));
    }
    for (const view of views) {
      const isActive = view.dataset.view === name;
      view.classList.toggle('active', isActive);
      view.hidden = !isActive;
    }
  }

  function bindEvents() {
    const personaSelect = $('#persona-select');
    personaSelect.addEventListener('change', () => {
      const selected = state.personas.find((p) => p.id === personaSelect.value) || null;
      if (selected) selectPersona(selected);
    });

    $('#ask-form').addEventListener('submit', handleAskSubmit);
    $('#timeline-form').addEventListener('submit', handleTimelineSubmit);
    $('#summarize-form').addEventListener('submit', handleSummarizeSubmit);

    for (const button of document.querySelectorAll('.tab-btn')) {
      button.addEventListener('click', () => activateTab(button.dataset.tab));
    }
    const openTimeline = $('#open-timeline-btn');
    if (openTimeline) openTimeline.addEventListener('click', () => activateTab('timeline'));
  }

  function registerServiceWorker() {
    if (!('serviceWorker' in navigator)) return;
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => {
        // The app still works online when registration is unavailable (e.g. plain HTTP on a LAN).
      });
    });
  }

  function setupInstallPrompt() {
    const installButton = $('#install-btn');
    if (!installButton) return;
    let deferredPrompt = null;
    window.addEventListener('beforeinstallprompt', (event) => {
      event.preventDefault();
      deferredPrompt = event;
      installButton.hidden = false;
    });
    installButton.addEventListener('click', async () => {
      if (!deferredPrompt) return;
      deferredPrompt.prompt();
      try {
        await deferredPrompt.userChoice;
      } finally {
        deferredPrompt = null;
        installButton.hidden = true;
      }
    });
    window.addEventListener('appinstalled', () => {
      deferredPrompt = null;
      installButton.hidden = true;
    });
  }

  bindEvents();
  setupInstallPrompt();
  registerServiceWorker();
  loadPersonas();
})();
