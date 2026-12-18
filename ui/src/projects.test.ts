import { describe, expect, it } from 'vitest';
import {
  createProject,
  deleteProject,
  keepExisting,
  loadProjects,
  moveToProject,
  PROJECTS_KEY,
  projectOf,
  removeFromProjects,
  saveProjects,
  updateProject,
  type Project,
} from './projects';

function memoryStore() {
  const data = new Map<string, string>();
  return { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => void data.set(k, v), data };
}

function twoProjects(): [Project[], Project, Project] {
  const [one, a] = createProject([], 'p1', '  Budget 2001 ', 'Q3 numbers', 10);
  const [two, b] = createProject(one, 'p1', 'Hiring', '', 20);
  return [two, a!, b!];
}

describe('project store', () => {
  it('creates a project for a persona and ignores a blank name', () => {
    const [all, a] = twoProjects();
    expect(all).toHaveLength(2);
    expect(a).toMatchObject({ persona: 'p1', name: 'Budget 2001', note: 'Q3 numbers', created: 10, conversations: [] });
    const [same, none] = createProject(all, 'p1', '   ');
    expect(none).toBeNull();
    expect(same).toBe(all);
  });

  it('renames and edits the note, keeping the old name when the new one is blank', () => {
    const [all, a] = twoProjects();
    const renamed = updateProject(all, a.id, { name: 'Budget', note: 'new note' }, 30);
    expect(renamed.find((p) => p.id === a.id)).toMatchObject({ name: 'Budget', note: 'new note', updated: 30 });
    expect(updateProject(renamed, a.id, { name: '  ' }).find((p) => p.id === a.id)!.name).toBe('Budget');
  });

  it('moves a conversation into one project only', () => {
    const [all, a, b] = twoProjects();
    let next = moveToProject(all, 'c1', a.id);
    next = moveToProject(next, 'c2', a.id);
    expect(projectOf(next, 'c1')!.id).toBe(a.id);
    next = moveToProject(next, 'c1', b.id);
    expect(projectOf(next, 'c1')!.id).toBe(b.id);
    expect(next.find((p) => p.id === a.id)!.conversations).toEqual(['c2']);
    expect(moveToProject(next, 'c3', 'missing')).toBe(next);
  });

  it('removes a conversation from its project', () => {
    const [all, a] = twoProjects();
    const next = removeFromProjects(moveToProject(all, 'c1', a.id), ['c1']);
    expect(projectOf(next, 'c1')).toBeNull();
    expect(next.find((p) => p.id === a.id)!.conversations).toEqual([]);
  });

  it('cleans the membership of deleted or evicted conversations', () => {
    const [all, a, b] = twoProjects();
    let next = moveToProject(moveToProject(moveToProject(all, 'c1', a.id), 'c2', a.id), 'c3', b.id);
    next = keepExisting(next, ['c2']);
    expect(next.find((p) => p.id === a.id)!.conversations).toEqual(['c2']);
    expect(next.find((p) => p.id === b.id)!.conversations).toEqual([]);
  });

  it('deletes a project without touching the others', () => {
    const [all, a, b] = twoProjects();
    expect(deleteProject(all, a.id).map((p) => p.id)).toEqual([b.id]);
  });

  it('persists under a versioned key and survives bad data', () => {
    const store = memoryStore();
    const [all, a] = twoProjects();
    saveProjects(moveToProject(all, 'c1', a.id), store);
    expect([...store.data.keys()]).toEqual([PROJECTS_KEY]);
    const loaded = loadProjects(store);
    expect(loaded).toHaveLength(2);
    expect(projectOf(loaded, 'c1')!.name).toBe('Budget 2001');

    store.setItem(PROJECTS_KEY, '{not json');
    expect(loadProjects(store)).toEqual([]);
    store.setItem(PROJECTS_KEY, JSON.stringify([{ id: 'x' }, { id: 'y', persona: 'p', name: 'Ok', conversations: ['c', 3] }]));
    expect(loadProjects(store)).toEqual([{ id: 'y', persona: 'p', name: 'Ok', note: '', conversations: ['c'] }]);
    expect(loadProjects(null)).toEqual([]);
  });
});
