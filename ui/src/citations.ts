import type { AnswerBody } from './types';

/** Sources numbered in the order the answer first cites them. */
export function citationNumbers(answer: AnswerBody | null): Map<string, number> {
  const numbers = new Map<string, number>();
  for (const s of answer?.sentences ?? []) for (const d of s.sources) if (!numbers.has(d)) numbers.set(d, numbers.size + 1);
  for (const s of answer?.sources ?? []) if (!numbers.has(s.doc_id)) numbers.set(s.doc_id, numbers.size + 1);
  return numbers;
}
