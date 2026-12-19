import { readSse } from './sse';
import type { About, AnswerBody, Front, Me, Persona, SummaryBody } from './types';

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, persona: string | null, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (persona) headers.set('X-Persona', persona);
  if (init.body) headers.set('Content-Type', 'application/json');
  const r = await fetch(path, { ...init, headers });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const body = await r.json();
      if (typeof body?.detail === 'string') detail = body.detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(r.status, detail);
  }
  return r.json() as Promise<T>;
}

export const api = {
  about: () => call<About>('/about', null),
  me: () => call<Me>('/me', null),
  login: (username: string, password: string) =>
    call<Me>('/login', null, { method: 'POST', body: JSON.stringify({ username, password }) }),
  logout: () => call<{ ok: boolean }>('/logout', null, { method: 'POST' }),
  personas: () => call<Persona[]>('/personas', null),
  ready: () => call<{ ready: boolean }>('/ready', null),
  timeline: (question: string, persona: string, signal?: AbortSignal) =>
    call<Front>('/timeline', persona, { method: 'POST', body: JSON.stringify({ question }), signal }),
  summarize: (text: string, title: string, persona: string, signal?: AbortSignal) =>
    call<SummaryBody>('/summarize', persona, { method: 'POST', body: JSON.stringify({ text, title }), signal }),
};

export interface AskHandlers {
  onFront: (front: Front) => void;
  onAnswer: (answer: AnswerBody) => void;
  onStatus?: (step: 'general') => void;
}

/** POST /ask/stream: the versions arrive first, the answer when the model is done. */
export async function askStream(
  question: string,
  persona: string,
  handlers: AskHandlers,
  signal: AbortSignal,
  context: string[] = [],
) {
  const r = await fetch('/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Persona': persona, Accept: 'text/event-stream' },
    body: JSON.stringify({ question, context: context.slice(-3) }),
    signal,
  });
  if (!r.ok || !r.body) throw new ApiError(r.status, r.statusText);
  let answered = false;
  for await (const ev of readSse(r.body)) {
    const data = JSON.parse(ev.data);
    if (ev.event === 'front') handlers.onFront(data as Front);
    else if (ev.event === 'status') handlers.onStatus?.(data.step);
    else if (ev.event === 'answer') {
      answered = true;
      handlers.onAnswer(data as AnswerBody);
    } else if (ev.event === 'error') throw new ApiError(500, String(data.error ?? 'error'));
  }
  if (!answered) throw new ApiError(502, 'the stream ended before the answer');
}
