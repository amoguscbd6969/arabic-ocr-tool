import type { Job } from './workspace';
import { defaultPreferences, type Preferences } from './config';
import { providers, isProvider, validateKey, directProvider, providerBody, type Provider } from './providers';

export type LocalKey = { id: string; name: string; provider?: Provider; suffix: string; created: number; active: boolean; paused: boolean; fingerprint: string; encrypted: ArrayBuffer; iv: Uint8Array };
type PublicKey = Omit<LocalKey, 'fingerprint' | 'encrypted' | 'iv'>;
export type KeyList = { keys: PublicKey[]; has_key: boolean };
let database: Promise<IDBDatabase> | undefined;
let databaseName = 'arabic-ocr-private';
export function selectAccountStorage(accountId: string | null) {
  const name = accountId ? `arabic-ocr-private-${accountId}` : 'arabic-ocr-private';
  if (databaseName === name) return;
  void database?.then(db => db.close(), () => {});
  database = undefined;
  databaseName = name;
}
function openDatabase() {
  database ??= new Promise<IDBDatabase>((resolve, reject) => {
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => { for (const name of ['keys', 'history', 'settings']) request.result.createObjectStore(name, { keyPath: 'id' }); };
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
  });
  return database;
}
async function read<T>(store: string, id: string): Promise<T | undefined> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => { const request = db.transaction(store).objectStore(store).get(id); request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); });
}
async function all<T>(store: string): Promise<T[]> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => { const request = db.transaction(store).objectStore(store).getAll(); request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); });
}
async function write(store: string, value: unknown, remove?: string) {
  const db = await openDatabase();
  return new Promise<void>((resolve, reject) => {
    const transaction = db.transaction(store, 'readwrite');
    const target = transaction.objectStore(store);
    if (remove) target.delete(remove); else target.put(value);
    transaction.oncomplete = () => resolve(); transaction.onerror = () => reject(transaction.error); transaction.onabort = () => reject(transaction.error ?? new Error('Không thể lưu dữ liệu local.'));
  });
}
async function masterKey(): Promise<CryptoKey> {
  if (!crypto.subtle) throw new Error('Cần HTTPS hoặc localhost để mã hóa key trong trình duyệt.');
  const candidate = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction('settings', 'readwrite');
    const store = transaction.objectStore('settings'); const request = store.get('master'); let key: CryptoKey;
    request.onsuccess = () => { key = request.result?.key ?? candidate; if (!request.result) store.put({ id: 'master', key }); };
    transaction.oncomplete = () => resolve(key); transaction.onerror = () => reject(transaction.error);
  });
}
export async function localKeys(): Promise<KeyList> {
  const keys = await all<LocalKey>('keys');
  return { keys: keys.map(({ id, name, provider = 'openrouter', suffix, created, active, paused }) => ({ id, name, provider, suffix, created, active, paused })), has_key: keys.some(key => key.active && !key.paused) };
}
export async function activeKey(provider: Provider = 'openrouter'): Promise<string> {
  const item = (await all<LocalKey>('keys')).find(key => (key.provider ?? 'openrouter') === provider && key.active && !key.paused);
  if (!item) throw new Error(`Chọn key ${providers[provider].name} đang hoạt động trong trình duyệt này.`);
  return new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: new Uint8Array(item.iv) }, await masterKey(), item.encrypted));
}
export async function addLocalKey(name: string, key: string, provider: Provider = 'openrouter') {
  if (!isProvider(provider)) throw new Error('Provider không hợp lệ.');
  key = key.trim();
  validateKey(provider, key);
  const fingerprint = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key))), byte => byte.toString(16).padStart(2, '0')).join('');
  const existing = await all<LocalKey>('keys'); const duplicate = existing.find(item => item.fingerprint === fingerprint && (item.provider ?? 'openrouter') === provider);
  if (duplicate) return manageLocalKey(duplicate.id, 'active');
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const encrypted = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await masterKey(), new TextEncoder().encode(key));
  const item: LocalKey = { id: crypto.randomUUID(), name: name.trim().slice(0, 80) || providers[provider].name, provider, suffix: key.slice(-4), created: Date.now() / 1000, active: true, paused: false, fingerprint, encrypted, iv };
  await mutateKeys(store => {
    const request = store.getAll(); request.onsuccess = () => { for (const current of request.result as LocalKey[]) if ((current.provider ?? 'openrouter') === provider) store.put({ ...current, active: false }); store.put(item); };
  });
  return localKeys();
}
async function mutateKeys(change: (store: IDBObjectStore) => void) {
  const db = await openDatabase();
  return new Promise<void>((resolve, reject) => { const transaction = db.transaction('keys', 'readwrite'); change(transaction.objectStore('keys')); transaction.oncomplete = () => resolve(); transaction.onerror = () => reject(transaction.error); transaction.onabort = () => reject(new Error('Không thể thay đổi key.')); });
}
export async function manageLocalKey(id: string, action: 'active' | 'remove' | 'pause' | 'resume') {
  let error = '';
  await mutateKeys(store => {
    const request = store.getAll(); request.onsuccess = () => {
      const keys = request.result as LocalKey[]; const selected = keys.find(item => item.id === id);
      if (!selected) { error = 'Không tìm thấy key local.'; return; }
      if (action === 'active' && selected.paused) { error = 'Hãy tiếp tục key trước khi sử dụng.'; return; }
      if (action === 'remove') { store.delete(id); return; }
      for (const item of keys) {
        if (action === 'active' && (item.provider ?? 'openrouter') === (selected.provider ?? 'openrouter')) store.put({ ...item, active: item.id === id });
        else if (item.id === id) store.put({ ...item, paused: action === 'pause', active: action === 'pause' ? false : item.active });
      }
    };
  });
  if (error) throw new Error(error);
  return localKeys();
}
export const localHistory = async () => (await all<Job>('history')).sort((a, b) => (b.created ?? 0) - (a.created ?? 0));
export const readLocalJob = (id: string) => read<Job>('history', id);
export const saveLocalJob = (job: Job) => write('history', job);
export const deleteLocalJob = (id: string) => write('history', undefined, id);
export async function localPreferences(): Promise<Preferences> { return { ...defaultPreferences, ...(await read<{ value: Preferences }>('settings', 'preferences'))?.value }; }
export async function saveLocalPreferences(value: Preferences) { await write('settings', { id: 'preferences', value }); return value; }
export async function localUsage() {
  const jobs = await localHistory(); const totals = jobs.flatMap(job => job.result?.usage ? [job.result.usage.total] : []);
  return { jobs: jobs.length, calls: totals.reduce((n, t) => n + t.calls, 0), estimated_cost_usd: totals.reduce((n, t) => n + (t.estimated_cost_usd ?? 0), 0), reported_cost_usd: totals.reduce((n, t) => n + (t.reported_cost_usd ?? 0), 0), reported_jobs: totals.filter(t => t.reported_cost_usd != null).length };
}
export async function localBalance() {
  const response = await fetch('https://openrouter.ai/api/v1/key', { headers: { Authorization: `Bearer ${await activeKey()}` } });
  if (!response.ok) throw new Error(`OpenRouter HTTP ${response.status}`);
  const { data } = await response.json(); return { key_id: '', limit_remaining: data.limit_remaining, usage: data.usage, checked_at: Date.now() / 1000 };
}
export async function serveProviderRequest(jid: string, pending: { id: string; body: Record<string, unknown> }, allowed: string[], csrf: string, signal: AbortSignal) {
  let reply: { status: number; body: Record<string, unknown> };
  const model = pending.body.model;
  if (typeof model !== 'string' || !allowed.includes(model)) reply = { status: 400, body: { error: { message: 'Model không được cho phép trong cấu hình local.' } } };
  else {
    try {
      const preferred = directProvider(model);
      const available = (await localKeys()).keys;
      const provider = available.some(item => (item.provider ?? 'openrouter') === preferred && item.active && !item.paused) ? preferred : 'openrouter';
      const key = await activeKey(provider);
      const timeout = new AbortController(); const timer = setTimeout(() => timeout.abort(), 125000);
      const abort = () => timeout.abort(); signal.addEventListener('abort', abort, { once: true });
      try {
        const response = await fetch(providers[provider].endpoint, { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(providerBody(provider, pending.body)), signal: timeout.signal });
        const data = await response.json().catch(() => ({ error: { message: `${providers[provider].name} HTTP ${response.status}` } }));
        // The worker uses OpenRouter model IDs for attribution. Direct provider
        // token counts remain useful, but router pricing is not direct billing.
        if (provider !== 'openrouter') data.model = model;
        reply = { status: response.status, body: JSON.parse(JSON.stringify(data).split(key).join('[REDACTED]')) };
      } finally { clearTimeout(timer); signal.removeEventListener('abort', abort); }
    } catch { reply = { status: 503, body: { error: { message: 'Không thể gọi provider. Kiểm tra key đang hoạt động cho model, mạng hoặc CORS.' } } }; }
  }
  if (signal.aborted) return;
  const response = await fetch(`/api/jobs/${jid}/provider/${pending.id}`, { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf }, body: JSON.stringify(reply), signal });
  if (!response.ok) throw new Error('Không thể trả kết quả provider cho worker.');
}

function base64(bytes: Uint8Array) {
  let result = ''; for (let offset = 0; offset < bytes.length; offset += 32768) result += String.fromCharCode(...bytes.subarray(offset, offset + 32768));
  return btoa(result);
}
function unbase64(text: string) { return Uint8Array.from(atob(text), char => char.charCodeAt(0)); }
async function backupKey(password: string, salt: Uint8Array<ArrayBuffer>) {
  if (password.length < 12) throw new Error('Mật khẩu sao lưu cần ít nhất 12 ký tự.');
  const material = await crypto.subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveKey']);
  return crypto.subtle.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt, iterations: 600000 }, material, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
}
export async function exportLocalBackup(password: string): Promise<Blob> {
  const master = await masterKey();
  const keys = await Promise.all((await all<LocalKey>('keys')).map(async item => ({ ...item, encrypted: undefined, iv: undefined, fingerprint: undefined,
    token: new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: new Uint8Array(item.iv) }, master, item.encrypted)) })));
  const history = await Promise.all((await localHistory()).map(async job => ({ ...job, localFiles: await Promise.all((job.localFiles ?? []).map(async file => ({ name: file.name, type: file.type, lastModified: file.lastModified, data: base64(new Uint8Array(await file.arrayBuffer())) }))) })));
  const salt = crypto.getRandomValues(new Uint8Array(16)); const iv = crypto.getRandomValues(new Uint8Array(12));
  const encrypted = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await backupKey(password, salt), new TextEncoder().encode(JSON.stringify({ keys, history, preferences: await localPreferences() })));
  return new Blob([JSON.stringify({ format: 'arabic-ocr-local-backup-v1', salt: base64(salt), iv: base64(iv), data: base64(new Uint8Array(encrypted)) })], { type: 'application/json' });
}
export async function importLocalBackup(file: File, password: string) {
  const envelope = JSON.parse(await file.text());
  if (envelope.format !== 'arabic-ocr-local-backup-v1') throw new Error('Định dạng sao lưu không hỗ trợ.');
  let payload;
  try { payload = JSON.parse(new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: unbase64(envelope.iv) }, await backupKey(password, unbase64(envelope.salt)), unbase64(envelope.data)))); }
  catch { throw new Error('Mật khẩu sai hoặc bản sao lưu bị hỏng.'); }
  if (!Array.isArray(payload.keys) || !Array.isArray(payload.history) || !['vi', 'en', 'ar'].includes(payload.preferences?.language)) throw new Error('Bản sao lưu không hợp lệ.');
  const master = await masterKey(); const existing = await all<LocalKey>('keys');
  const prepared: LocalKey[] = [];
  for (const item of payload.keys) {
    const provider = item.provider ?? 'openrouter';
    if (!isProvider(provider) || typeof item.token !== 'string') throw new Error('Bản sao lưu chứa key không hợp lệ.');
    validateKey(provider, item.token);
    const fingerprint = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(item.token))), byte => byte.toString(16).padStart(2, '0')).join('');
    const iv = crypto.getRandomValues(new Uint8Array(12));
    prepared.push({ id: existing.find(key => key.fingerprint === fingerprint && (key.provider ?? 'openrouter') === provider)?.id ?? crypto.randomUUID(), provider, name: String(item.name).slice(0, 80), suffix: item.token.slice(-4), created: Number(item.created) || Date.now() / 1000, paused: !!item.paused, active: !!item.active && !item.paused, fingerprint, iv, encrypted: await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, master, new TextEncoder().encode(item.token)) });
  }
  const history: Job[] = payload.history.map((job: Omit<Job, 'localFiles'> & { localFiles: { name: string; type: string; lastModified: number; data: string }[] }) => {
    if (typeof job.id !== 'string' || !job.id || !['ocr', 'ocr_translate', 'translate', 'evaluate_ocr', 'evaluate_translation'].includes(job.mode ?? '')) throw new Error('Lịch sử sao lưu không hợp lệ.');
    return { ...job, status: ['queued', 'running'].includes(job.status) ? 'failed' : job.status, localFiles: (job.localFiles ?? []).map(file => new File([unbase64(file.data)], file.name, { type: file.type, lastModified: file.lastModified })) };
  });
  const db = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(['keys', 'history', 'settings'], 'readwrite');
    const keys = tx.objectStore('keys');
    const activated = new Set(prepared.filter(item => item.active).map(item => item.provider ?? 'openrouter'));
    for (const item of existing) if (activated.has(item.provider ?? 'openrouter')) keys.put({ ...item, active: false });
    const selected = new Set<Provider>();
    for (const item of prepared) { const provider = item.provider ?? 'openrouter'; if (item.active) { item.active = !selected.has(provider); selected.add(provider); } keys.put(item); }
    for (const job of history) tx.objectStore('history').put(job);
    tx.objectStore('settings').put({ id: 'preferences', value: { ...defaultPreferences, ...payload.preferences } });
    tx.oncomplete = () => resolve(); tx.onerror = () => reject(tx.error); tx.onabort = () => reject(new Error('Không đủ dung lượng để khôi phục.'));
  });
  for (let index = 0; index < prepared.length; index++) {
    const stored = await read<LocalKey>('keys', prepared[index].id);
    if (!stored) throw new Error('Chưa xác nhận được key local.');
    const token = new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: new Uint8Array(stored.iv) }, master, stored.encrypted));
    if (token !== payload.keys[index].token) throw new Error('Key local chưa đồng bộ chính xác.');
  }
  for (const original of history) {
    const stored = await readLocalJob(original.id);
    if (!stored || JSON.stringify({ ...stored, localFiles: undefined }) !== JSON.stringify({ ...original, localFiles: undefined }) || stored.localFiles?.length !== original.localFiles?.length) throw new Error('Lịch sử local chưa đồng bộ chính xác.');
    for (let index = 0; index < (original.localFiles?.length ?? 0); index++) {
      const expected = base64(new Uint8Array(await original.localFiles![index].arrayBuffer()));
      const actual = base64(new Uint8Array(await stored.localFiles![index].arrayBuffer()));
      if (actual !== expected) throw new Error('File local chưa đồng bộ chính xác.');
    }
  }
  return { keys: prepared.length, history: history.length, files: history.reduce((n, job) => n + (job.localFiles?.length ?? 0), 0) };
}
