import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { activeKey, addLocalKey, deleteLocalJob, exportLocalBackup, importLocalBackup, localHistory, localKeys, localPreferences, manageLocalKey, saveLocalJob, saveLocalPreferences, selectAccountStorage, serveProviderRequest } from './localData';
import { defaultPreferences } from './config';
import { directProvider, providerBody } from './providers';

beforeEach(async () => {
  await localKeys();
  const db = await new Promise<IDBDatabase>((resolve, reject) => { const request = indexedDB.open('arabic-ocr-private'); request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); });
  await new Promise<void>(resolve => { const tx = db.transaction(['keys', 'history', 'settings'], 'readwrite'); for (const name of ['keys', 'history', 'settings']) tx.objectStore(name).clear(); tx.oncomplete = () => resolve(); });
  vi.restoreAllMocks();
});

describe('browser-only data', () => {
  it('isolates locally encrypted keys between accounts on the same browser', async () => {
    try {
      selectAccountStorage('account-a');
      const token = 'sk-or-test-account-a-key-123456789';
      await addLocalKey('A', token);
      selectAccountStorage('account-b');
      expect(await localKeys()).toEqual({ keys: [], has_key: false });
      selectAccountStorage('account-a');
      expect(await activeKey()).toBe(token);
    } finally {
      selectAccountStorage(null);
    }
  });
  it('keeps independent provider keys active and restores them from backups', async () => {
    const router = 'sk-or-test-provider-key-123456789012';
    const google = 'AIza-test-google-provider-key-123456789';
    const openai = 'sk-test-openai-provider-key-123456789012';
    await addLocalKey('Router', router);
    await addLocalKey('Google', google, 'google');
    await addLocalKey('OpenAI', openai, 'openai');
    expect((await localKeys()).keys.filter(key => key.active)).toHaveLength(3);
    expect(await activeKey()).toBe(router);
    expect(await activeKey('google')).toBe(google);
    await expect(addLocalKey('Wrong provider', router, 'google')).rejects.toThrow();
    const replacement = await addLocalKey('Google 2', google + '2', 'google');
    expect(await activeKey('google')).toBe(google + '2');
    expect(await activeKey()).toBe(router);
    const backup = new File([await exportLocalBackup('multi-provider-backup')], 'backup.json');
    for (const key of replacement.keys) await manageLocalKey(key.id, 'remove');
    await importLocalBackup(backup, 'multi-provider-backup');
    expect(await activeKey('google')).toBe(google + '2');
    expect(await activeKey('openai')).toBe(openai);
    expect(await activeKey()).toBe(router);
    const selected = (await localKeys()).keys.find(key => key.provider === 'google' && key.active)!;
    await manageLocalKey(selected.id, 'pause');
    await expect(activeKey('google')).rejects.toThrow();
    expect(await activeKey()).toBe(router);
  });
  it('routes Gemini to Google without exposing the key to the OCR backend', async () => {
    const secret = 'AIza-test-google-provider-key-123456789';
    await addLocalKey('Google', secret, 'google');
    const fetch = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ model: 'gemini-3-flash-preview', choices: [{ message: { content: secret } }] }), { status: 200 }))
      .mockResolvedValueOnce(new Response('{}', { status: 200 }));
    await serveProviderRequest('job', { id: 'request', body: { model: 'google/gemini-3-flash-preview', messages: [], provider: { order: ['test'] }, reasoning: { enabled: false } } }, ['google/gemini-3-flash-preview'], 'csrf', new AbortController().signal);
    expect(fetch.mock.calls[0][0]).toBe('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions');
    const body = JSON.parse(String(fetch.mock.calls[0][1]?.body));
    expect(body.model).toBe('gemini-3-flash-preview');
    expect(body.provider).toBeUndefined();
    expect(body.reasoning).toBeUndefined();
    expect(JSON.stringify(fetch.mock.calls[1])).not.toContain(secret);
  });
  it('keeps explicit free models on OpenRouter and does not send a Google key to it', async () => {
    await addLocalKey('Google', 'AIza-test-google-provider-key-123456789', 'google');
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }));
    const model = 'google/gemini-test:free';
    await serveProviderRequest('job', { id: 'request', body: { model, messages: [] } }, [model], 'csrf', new AbortController().signal);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch.mock.calls[0][0]).toBe('/api/jobs/job/provider/request');
    expect(JSON.parse(String(fetch.mock.calls[0][1]?.body)).status).toBe(503);
  });
  it('uses native model IDs and request fields for direct providers', () => {
    expect(directProvider('openai/gpt-test')).toBe('openai');
    expect(directProvider('mistralai/mistral-small-latest')).toBe('mistral');
    expect(directProvider('google/gemma-test:free')).toBe('openrouter');
    expect(providerBody('openai', { model: 'openai/gpt-test', messages: [], max_tokens: 100, provider: {} })).toEqual({ model: 'gpt-test', messages: [], max_completion_tokens: 100, stream: false });
    expect(providerBody('mistral', { model: 'mistralai/mistral-small-latest', messages: [] }).model).toBe('mistral-small-latest');
  });
  it('adds, selects and pauses encrypted local keys without HTTP requests', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch');
    const secret = 'sk-or-test-only-browser-key-1234567890';
    const result = await addLocalKey('Personal', secret);
    expect(fetch).not.toHaveBeenCalled();
    expect(JSON.stringify(result)).not.toContain(secret);
    expect(await activeKey()).toBe(secret);
    await manageLocalKey(result.keys[0].id, 'pause');
    await expect(activeKey()).rejects.toThrow();
    await expect(manageLocalKey(result.keys[0].id, 'active')).rejects.toThrow();
    await manageLocalKey(result.keys[0].id, 'resume');
    await manageLocalKey(result.keys[0].id, 'active');
    expect(await activeKey()).toBe(secret);
    await manageLocalKey(result.keys[0].id, 'remove');
    expect((await localKeys()).keys).toHaveLength(0);
  });
  it('saves original input/output and preferences locally with no history cap', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch');
    for (let i = 0; i < 105; i++) await saveLocalJob({ id: String(i), status: 'completed', created: i, result: { outputs: [{ name: 'sample', text: 'input', translation: 'output' }] } });
    expect(await localHistory()).toHaveLength(105);
    await saveLocalPreferences({ ...defaultPreferences, language: 'ar', theme: 'dark' });
    expect((await localPreferences()).theme).toBe('dark');
    await deleteLocalJob('10');
    expect(await localHistory()).toHaveLength(104);
    expect(fetch).not.toHaveBeenCalled();
  });
  it('sends the key only to OpenRouter, redacting it from the backend reply', async () => {
    const secret = 'sk-or-browser-only-test-123456789012';
    await addLocalKey('test', secret);
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(JSON.stringify({ model: 'allowed/model', choices: [{ message: { content: secret } }] }), { status: 200 })).mockResolvedValueOnce(new Response('{}', { status: 200 }));
    await serveProviderRequest('job', { id: 'request', body: { model: 'allowed/model', messages: [] } }, ['allowed/model'], 'csrf', new AbortController().signal);
    expect(fetch.mock.calls[0][0]).toBe('https://openrouter.ai/api/v1/chat/completions');
    expect((fetch.mock.calls[0][1]?.headers as Record<string, string>).Authorization).toBe('Bearer ' + secret);
    expect(fetch.mock.calls[1][0]).toBe('/api/jobs/job/provider/request');
    expect(JSON.stringify(fetch.mock.calls[1])).not.toContain(secret);
  });
  it('rejects provider requests for models outside the locally chosen plan', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }));
    await serveProviderRequest('job', { id: 'request', body: { model: 'unapproved/expensive' } }, ['allowed/free'], 'csrf', new AbortController().signal);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch.mock.calls[0][0]).toBe('/api/jobs/job/provider/request');
    expect(JSON.parse(String(fetch.mock.calls[0][1]?.body)).status).toBe(400);
  });
  it('round-trips password-encrypted backups including files and keys', async () => {
    const secret = 'sk-or-backup-test-only-123456789012';
    const keys = await addLocalKey('backup test', secret);
    await saveLocalJob({ id: 'backup-job', mode: 'ocr', status: 'completed', localFiles: [new File(['Original document'], 'input.txt', { type: 'text/plain' })], result: { outputs: [{ name: 'input.txt', text: 'OCR result', translation: '' }] } });
    const blob = await exportLocalBackup('backup-password-123');
    expect(await blob.text()).not.toContain(secret);
    expect(await blob.text()).not.toContain('OCR result');
    const file = new File([blob], 'backup.json');
    await expect(importLocalBackup(file, 'wrong-password-123')).rejects.toThrow();
    await manageLocalKey(keys.keys[0].id, 'remove');
    await deleteLocalJob('backup-job');
    await importLocalBackup(file, 'backup-password-123');
    expect(await activeKey()).toBe(secret);
    const restored = (await localHistory())[0];
    expect(await restored.localFiles?.[0].text()).toBe('Original document');
    expect(restored.result?.outputs?.[0].text).toBe('OCR result');
  });
});
