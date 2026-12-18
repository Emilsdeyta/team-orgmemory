// Projects group conversations under a name and a note. Like the history they live in this browser
// only (localStorage) and belong to one persona. A conversation is in at most one project; the
// project keeps the membership so the conversation records stay as they are.
import { newId } from './conversations';

export interface Project {
  id: string;
  persona: string;
  name: string;
  note: string;
  created: number;
  updated: number;
  conversations: string[]; // conversation ids, newest move first
}

export const PROJECTS_KEY = 'om.projects.v1';
export const MAX_NAME = 80;
export const MAX_NOTE = 2000;
const MAX_PROJECTS = 50;

type Store = Pick<Storage, 'getItem' | 'setItem'>;
const browserStore = (): Store | null => (typeof localStorage === 'undefined' ? null : localStorage);

const valid = (p: Partial<Project> | null): p is Project =>
  !!p && typeof p.id === 'string' && typeof p.persona === 'string' && typeof p.name === 'string' && Array.isArray(p.conversations);

export function loadProjects(store: Store | null = browserStore()): Project[] {
  try {
    const raw = store?.getItem(PROJECTS_KEY);
    const list = raw ? (JSON.parse(raw) as Partial<Project>[]) : [];
    if (!Array.isArray(list)) return [];
    return list.filter(valid).map((p) => ({
      ...p,
      note: typeof p.note === 'string' ? p.note : '',
      conversations: p.conversations.filter((id) => typeof id === 'string'),
    }));
  } catch {
    return [];
  }
}

export function saveProjects(all: Project[], store: Store | null = browserStore()) {
  try {
    store?.setItem(PROJECTS_KEY, JSON.stringify(all.slice(0, MAX_PROJECTS)));
  } catch {
    /* storage full or private mode: projects are a convenience, never an error */
  }
}

/** A new project for one persona; a blank name creates nothing. */
export function createProject(
  all: Project[],
  persona: string,
  name: string,
  note = '',
  now = Date.now(),
): [Project[], Project | null] {
  const clean = name.trim().slice(0, MAX_NAME);
  if (!clean || !persona) return [all, null];
  const project: Project = { id: newId(), persona, name: clean, note: note.trim().slice(0, MAX_NOTE), created: now, updated: now, conversations: [] };
  return [[project, ...all], project];
}

/** Renames or re-notes a project; a blank name keeps the old one. */
export function updateProject(all: Project[], id: string, change: { name?: string; note?: string }, now = Date.now()): Project[] {
  return all.map((p) => {
    if (p.id !== id) return p;
    const name = change.name === undefined ? p.name : change.name.trim().slice(0, MAX_NAME) || p.name;
    const note = change.note === undefined ? p.note : change.note.slice(0, MAX_NOTE);
    return name === p.name && note === p.note ? p : { ...p, name, note, updated: now };
  });
}

/** Deleting a project keeps its conversations; they go back to the history. */
export const deleteProject = (all: Project[], id: string): Project[] => all.filter((p) => p.id !== id);

/** Puts a conversation in a project, taking it out of any other. */
export function moveToProject(all: Project[], conversationId: string, projectId: string, now = Date.now()): Project[] {
  if (!all.some((p) => p.id === projectId)) return all;
  return all.map((p) => {
    const rest = p.conversations.filter((id) => id !== conversationId);
    if (p.id === projectId) return { ...p, conversations: [conversationId, ...rest], updated: now };
    return rest.length === p.conversations.length ? p : { ...p, conversations: rest };
  });
}

/** Takes conversations out of whatever project holds them (used for "remove" and for deletes). */
export function removeFromProjects(all: Project[], conversationIds: Iterable<string>): Project[] {
  const gone = new Set(conversationIds);
  if (!gone.size) return all;
  return all.map((p) => (p.conversations.some((id) => gone.has(id)) ? { ...p, conversations: p.conversations.filter((id) => !gone.has(id)) } : p));
}

/** Drops ids of conversations that no longer exist (the history keeps only the newest 40). */
export function keepExisting(all: Project[], existing: Iterable<string>): Project[] {
  const known = new Set(existing);
  return all.map((p) => (p.conversations.every((id) => known.has(id)) ? p : { ...p, conversations: p.conversations.filter((id) => known.has(id)) }));
}

export const projectOf = (all: Project[], conversationId: string | null): Project | null =>
  (conversationId && all.find((p) => p.conversations.includes(conversationId))) || null;
