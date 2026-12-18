import { describe, expect, it } from 'vitest';
import { parseSse } from './sse';

describe('parseSse', () => {
  it('splits complete events and keeps the unfinished rest', () => {
    const { events, rest } = parseSse('event: front\ndata: {"a":1}\n\nevent: answer\ndata: {"b"');
    expect(events).toEqual([{ event: 'front', data: '{"a":1}' }]);
    expect(rest).toBe('event: answer\ndata: {"b"');
  });

  it('handles CRLF, comments, multi-line data and a missing event name', () => {
    const { events } = parseSse(': ping\r\n\r\ndata: one\r\ndata: two\r\n\r\n');
    expect(events).toEqual([{ event: 'message', data: 'one\ntwo' }]);
  });
});
