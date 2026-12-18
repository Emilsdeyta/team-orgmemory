import { describe, expect, it } from 'vitest';
import type { Conversation, Turn } from './conversations';
import { fold, searchConversations } from './search';

const turn = (question: string): Turn => ({ id: question, question, lens: null, front: null, answer: null, error: null, started: 1, finished: 2 });
const conv = (id: string, title: string, questions: string[] = [title]): Conversation => ({
  id,
  persona: 'p',
  title,
  updated: 1,
  turns: questions.map(turn),
});

describe('fold', () => {
  it('drops case and Azerbaijani diacritics', () => {
    expect(fold('Əmək Şöbəsi')).toBe('emek sobesi');
    expect(fold('İŞÇİ ığ çöü')).toBe('isci ig cou');
    expect(fold('Qərar QƏBUL edildi')).toBe('qerar qebul edildi');
    expect(fold('Café')).toBe('cafe');
  });
});

describe('searchConversations', () => {
  const list = [
    conv('a', 'Büdcə nə vaxt təsdiqlənib?'),
    conv('b', 'PRC meeting', ['PRC meeting', 'Who approved the Koch trading account?']),
    conv('c', 'İşçi seçimi'),
  ];

  it('returns everything for an empty query', () => {
    expect(searchConversations(list, '   ').map((h) => h.conversation.id)).toEqual(['a', 'b', 'c']);
  });

  it('matches ASCII spelling against Azerbaijani letters', () => {
    expect(searchConversations(list, 'budce').map((h) => h.conversation.id)).toEqual(['a']);
    expect(searchConversations(list, 'ISCI SECIM').map((h) => h.conversation.id)).toEqual(['c']);
    expect(searchConversations(list, 'təsdiq').map((h) => h.conversation.id)).toEqual(['a']);
  });

  it('searches the questions and reports the one that matched', () => {
    const hits = searchConversations(list, 'koch');
    expect(hits.map((h) => h.conversation.id)).toEqual(['b']);
    expect(hits[0].question).toBe('Who approved the Koch trading account?');
    expect(searchConversations(list, 'prc')[0].question).toBeNull();
  });

  it('needs every word and reports no matches', () => {
    expect(searchConversations(list, 'prc koch').map((h) => h.conversation.id)).toEqual(['b']);
    expect(searchConversations(list, 'prc budce')).toEqual([]);
  });
});
