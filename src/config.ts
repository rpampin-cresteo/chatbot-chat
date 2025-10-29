export interface AzureOpenAIConfig {
  endpoint: string;
  apiKey: string;
  deployment: string;
  apiVersion: string;
}

export interface AppConfig {
  port: number;
  logLevel: string;
  searchBaseUrl: string;
  azure: AzureOpenAIConfig;
  devUIEnabled: boolean;
  nodeEnv: string;
}

const DEFAULT_AZURE_API_VERSION = '2024-02-15-preview';

const parseNumber = (value: string | undefined, defaultValue: number): number => {
  if (!value) {
    return defaultValue;
  }
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : defaultValue;
};

export const loadConfig = (): AppConfig => {
  const {
    PORT,
    NODE_ENV,
    LOG_LEVEL,
    SEARCH_BASE_URL,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
  } = process.env;

  const rawNodeEnv = NODE_ENV?.trim() ?? '';
  const nodeEnv = rawNodeEnv || 'development';
  const normalizedNodeEnv = nodeEnv.toLowerCase();

  const endpoint = (AZURE_OPENAI_ENDPOINT ?? '').trim().replace(/\/$/, '');
  const azureConfig: AzureOpenAIConfig = {
    endpoint,
    apiKey: (AZURE_OPENAI_API_KEY ?? '').trim(),
    deployment: (AZURE_OPENAI_DEPLOYMENT ?? '').trim(),
    apiVersion: (AZURE_OPENAI_API_VERSION ?? DEFAULT_AZURE_API_VERSION).trim()
  };

  return {
    port: parseNumber(PORT, 5070),
    nodeEnv,
    logLevel: LOG_LEVEL?.trim() ?? 'info',
    searchBaseUrl: (SEARCH_BASE_URL ?? 'http://localhost:5050').trim().replace(/\/$/, ''),
    azure: azureConfig,
    devUIEnabled: normalizedNodeEnv === 'development'
  };
};
