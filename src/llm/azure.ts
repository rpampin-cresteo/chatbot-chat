import { createParser, type ParsedEvent, type ReconnectInterval } from 'eventsource-parser';
import type { ChatHistoryMessage, LlmUsage } from '../types.js';
import type { AzureOpenAIConfig } from '../config.js';

export interface ChatCompletionParams {
  messages: ChatHistoryMessage[];
  temperature?: number;
  topP?: number;
  maxTokens?: number;
  signal?: AbortSignal;
}

export interface StreamResult {
  usage?: LlmUsage;
  model?: string;
  finishReason?: string | null;
  provider: 'azure';
}

type TokenCallback = (token: string) => void | Promise<void>;

interface StreamOptions {
  params: ChatCompletionParams;
  onToken: TokenCallback;
}

type SseHandler = (data: string) => void | Promise<void>;

const DEFAULT_TEMPERATURE = 0.2;
const DEFAULT_TOP_P = 0.9;
const DEFAULT_MAX_TOKENS = 800;

const coerceDeltaText = (delta: any): string | undefined => {
  if (!delta) {
    return undefined;
  }
  if (typeof delta.content === 'string') {
    return delta.content;
  }
  if (Array.isArray(delta.content)) {
    const textParts = delta.content
      .map((part: any) => {
        if (!part) {
          return '';
        }
        if (typeof part === 'string') {
          return part;
        }
        if (typeof part.text === 'string') {
          return part.text;
        }
        if (typeof part.content === 'string') {
          return part.content;
        }
        return '';
      })
      .filter((part: string) => part.length > 0);
    if (textParts.length > 0) {
      return textParts.join('');
    }
  }
  return undefined;
};

const streamReadable = async (response: Response, handler: SseHandler): Promise<void> => {
  if (!response.body) {
    throw new Error('LLM streaming response did not include a body');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = createParser((event: ParsedEvent | ReconnectInterval) => {
    if (event.type !== 'event') {
      return;
    }
    void handler(event.data);
  });

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    parser.feed(decoder.decode(value, { stream: true }));
  }
};

const mapUsage = (rawUsage: Record<string, unknown> | undefined): LlmUsage | undefined => {
  if (!rawUsage) {
    return undefined;
  }

  const promptTokens = Number(rawUsage.prompt_tokens ?? rawUsage.promptTokens);
  const completionTokens = Number(rawUsage.completion_tokens ?? rawUsage.completionTokens);
  const totalTokens = Number(rawUsage.total_tokens ?? rawUsage.totalTokens ?? promptTokens + completionTokens);

  if (!Number.isFinite(promptTokens) || !Number.isFinite(completionTokens)) {
    return undefined;
  }

  const usage: LlmUsage = {
    promptTokens,
    completionTokens
  };

  if (Number.isFinite(totalTokens)) {
    usage.totalTokens = totalTokens;
  }

  return usage;
};

export class StreamingChatClient {
  private readonly azureConfig: AzureOpenAIConfig;

  constructor(azure: AzureOpenAIConfig) {
    this.azureConfig = azure;
  }

  private ensureAzureCredentials(): void {
    if (!this.azureConfig.endpoint || !this.azureConfig.apiKey || !this.azureConfig.deployment) {
      throw new Error(
        'Azure OpenAI credentials are not fully configured. Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT.'
      );
    }
  }

  private buildAzureUrl(): string {
    const base = this.azureConfig.endpoint.replace(/\/$/, '');
    return `${base}/openai/deployments/${this.azureConfig.deployment}/chat/completions?api-version=${this.azureConfig.apiVersion}`;
  }

  private async streamAzure({ params, onToken }: StreamOptions): Promise<StreamResult> {
    const temperature = params.temperature ?? DEFAULT_TEMPERATURE;
    const topP = params.topP ?? DEFAULT_TOP_P;
    const maxTokens = params.maxTokens ?? DEFAULT_MAX_TOKENS;

    const requestInit: RequestInit = {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'api-key': this.azureConfig.apiKey
      },
      body: JSON.stringify({
        messages: params.messages,
        temperature,
        top_p: topP,
        max_tokens: maxTokens,
        stream: true
      })
    };

    const response = await fetch(this.buildAzureUrl(), requestInit);

    if (!response.ok) {
      const errorBody = await response.text();
      throw new Error(`Azure OpenAI request failed (${response.status}): ${errorBody}`);
    }

    let usage: LlmUsage | undefined;
    let finishReason: string | null | undefined;
    let model: string | undefined;

    await streamReadable(response, async (data) => {
      if (data === '[DONE]') {
        return;
      }

      if (!data.trim()) {
        return;
      }

      let parsed: any;
      try {
        parsed = JSON.parse(data);
      } catch (error) {
        return;
      }

      model = parsed.model ?? model;
      const choice = parsed.choices?.[0];
      const tokenChunk = coerceDeltaText(choice?.delta);
      if (tokenChunk) {
        await onToken(tokenChunk);
      }

      if (choice?.finish_reason) {
        finishReason = choice.finish_reason;
      }

      if (parsed.usage) {
        usage = mapUsage(parsed.usage);
      }
    });

    return {
      provider: 'azure',
      usage,
      finishReason: finishReason ?? null,
      model
    };
  }

  async streamChatCompletion(params: ChatCompletionParams, onToken: TokenCallback): Promise<StreamResult> {
    this.ensureAzureCredentials();
    return this.streamAzure({ params, onToken });
  }
}
