export const providers = {
  openrouter: { name: 'OpenRouter', keysUrl: 'https://openrouter.ai/settings/keys', placeholder: 'sk-or-v1-…', endpoint: 'https://openrouter.ai/api/v1/chat/completions' },
  google: { name: 'Google AI Studio', keysUrl: 'https://aistudio.google.com/apikey', placeholder: 'AIza…', endpoint: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions' },
  openai: { name: 'OpenAI', keysUrl: 'https://platform.openai.com/api-keys', placeholder: 'sk-…', endpoint: 'https://api.openai.com/v1/chat/completions' },
  mistral: { name: 'Mistral', keysUrl: 'https://console.mistral.ai/api-keys', placeholder: 'Mistral API key', endpoint: 'https://api.mistral.ai/v1/chat/completions' },
} as const;
export type Provider = keyof typeof providers;
export function isProvider(value: unknown): value is Provider {
  return typeof value === 'string' && Object.hasOwn(providers, value);
}
export function validateKey(provider: Provider, key: string) {
  const valid = provider === 'openrouter' ? /^sk-or-[A-Za-z0-9_-]{16,500}$/.test(key)
    : provider === 'google' ? /^AIza[A-Za-z0-9_-]{20,200}$/.test(key)
    : provider === 'openai' ? /^sk-(?!or-)[A-Za-z0-9_-]{16,500}$/.test(key)
    : /^[A-Za-z0-9_-]{16,512}$/.test(key);
  if (!valid) throw new Error(`Key ${providers[provider].name} không hợp lệ.`);
}
// Keep explicitly free OpenRouter routes on OpenRouter. Direct-provider billing
// is governed by that provider's project, not an OpenRouter :free suffix.
export function directProvider(model: string): Provider {
  if (model.includes(':')) return 'openrouter';
  if (model.startsWith('google/gemini-')) return 'google';
  if (model.startsWith('openai/')) return 'openai';
  if (model.startsWith('mistralai/')) return 'mistral';
  return 'openrouter';
}
export function providerBody(provider: Provider, body: Record<string, unknown>) {
  if (provider === 'openrouter') return { ...body, stream: false };
  // Forward only supported common chat fields, excluding router-only options.
  const result: Record<string, unknown> = { model: String(body.model).split('/').slice(1).join('/'), messages: body.messages, stream: false };
  for (const field of ['temperature', 'top_p', 'max_tokens', 'response_format']) {
    if (body[field] !== undefined) result[field] = body[field];
  }
  if (provider === 'openai' && result.max_tokens !== undefined) {
    result.max_completion_tokens = result.max_tokens; delete result.max_tokens;
  }
  return result;
}
