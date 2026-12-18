// Shapes of the OrgMemory API (src/orgmemory/app/api.py, summarize.py).

export type Intent = 'as_of' | 'current' | 'history';
export type Scope = 'all' | 'accessible';

export interface Source {
  doc_id: string;
  date: string; // YYYY-MM-DD
  sender: string;
  subject: string;
  excerpt: string;
}

export interface Version extends Source {
  is_as_of: boolean;
  is_current: boolean;
}

export interface Plan {
  window: [string, string];
  intent: Intent;
  explicit_date: boolean;
}

export interface Resolution {
  as_of: Source | null;
  current: Source | null;
  changed: boolean;
}

export interface Front {
  found: boolean;
  scope: Scope;
  plan: Plan | null;
  resolution: Resolution | null;
  timeline: Version[];
  timings_ms: Record<string, number>;
}

export interface AnswerSentence {
  text: string;
  sources: string[];
}

export interface AnswerBody extends Front {
  sentences: AnswerSentence[];
  sources: Source[];
}

export interface Persona {
  id: string;
  alias: string;
  role: string;
  departments: string[];
  scope: Scope;
  restricted: boolean;
}

export interface About {
  version: string;
  tenant: string | null;
  corpus_now: string | null;
}

export interface SummaryBody {
  title: string;
  summary: { text: string; supported: boolean }[];
  decisions: string[];
  tasks: string[];
  parts: number;
}
