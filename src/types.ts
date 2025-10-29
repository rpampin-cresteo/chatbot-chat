export type ChatRole = 'system' | 'user' | 'assistant';

export interface ChatHistoryMessage {
  role: ChatRole;
  content: string;
}

export interface ChatRequestBody {
  message: string;
  history?: ChatHistoryMessage[];
  topN?: number;
}

export interface SearchResultItem {
  title: string;
  url: string | null;
  section: string | null;
  snippet: string;
  score: number;
  docId: string;
  source?: string | null;
  highlights?: string[];
}

export interface SearchResponseBody {
  query: string;
  lang: string;
  elapsedMs: {
    total: number;
    embed?: number;
    hybrid?: number;
    rerank?: number;
    compress?: number;
  };
  results: SearchResultItem[];
  meta: {
    candidates: number;
    rerankerModel: string | null;
    compression: boolean;
    fallback: string | null;
    tokensApprox?: number;
  };
}

export interface Citation {
  title: string;
  url: string;
  snippetId: string;
}

export interface LlmUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens?: number;
}

export interface FinalPayload {
  answer: string;
  citations: Citation[];
  confidence: number;
  usage?: LlmUsage;
  latencyMs: number;
}

export interface OrchestratorCallbacks {
  onToken: (token: string) => void | Promise<void>;
  onDone: (payload: FinalPayload) => void | Promise<void>;
  onError?: (error: unknown) => void | Promise<void>;
}
