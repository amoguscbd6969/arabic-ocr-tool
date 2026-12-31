import { useEffect, useState } from 'react';
import { autoModel, type Config, type ModelOption, type Plan } from './config';
import { useUI } from './Locale';

type RemoteModel = { id: string; architecture?: { input_modalities?: string[]; output_modalities?: string[] } };
const free = (id: string) => id === 'openrouter/free' || id.endsWith(':free');

export function planOptions(config: Config, plan: Plan, fallbacks: string[], all: boolean,
                            remote: RemoteModel[] = [], judge = false): ModelOption[] {
  const catalog: ModelOption[] = config.model_catalog ?? config.model_options.map(id => ({ id }));
  const known = new Map(catalog.map(item => [item.id, item]));
  const suggested = new Set(Object.values(config.profiles[plan]));
  if (judge) suggested.add(config.translation_judges[plan]);
  if (plan === 'free') fallbacks.filter(free).forEach(id => suggested.add(id));
  const ids = new Set(suggested);
  if (all) {
    if (remote.length) {
      for (const { id, architecture } of remote) {
        if (!architecture?.output_modalities?.includes('text') || id.endsWith(':batch')) continue;
        if (!architecture.input_modalities?.includes(judge ? 'text' : 'image') || id.length > 180) continue;
        if (/^[a-z0-9_.-]+\/[a-z0-9][a-z0-9_./:+-]*$/i.test(id)) ids.add(id);
      }
      catalog.filter(item => item.kind === 'local' || item.kind === 'auto').forEach(item => ids.add(item.id));
    } else catalog.forEach(item => ids.add(item.id));
  }
  return [...ids].map(id => known.get(id) ?? { id }).filter(item => {
    if (judge && (item.id === autoModel || item.kind === 'local')) return false;
    if (plan !== 'free') return true;
    return free(item.id) || item.id === autoModel || item.kind === 'local';
  });
}

export function useModelSearch() {
  const [all, setAll] = useState(false);
  const [remote, setRemote] = useState<RemoteModel[]>([]);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!all || remote.length) return;
    const controller = new AbortController();
    setFailed(false);
    fetch('https://openrouter.ai/api/v1/models', { credentials: 'omit', signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error();
        const { data } = await response.json();
        if (!Array.isArray(data) || !data.length || data.some(row => typeof row?.id !== 'string')) throw new Error();
        setRemote(data);
      })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [all, remote.length]);
  return { all, setAll, remote, failed };
}

export function ModelSearchToggle({ search, disabled }: { search: ReturnType<typeof useModelSearch>; disabled?: boolean }) {
  const tr = useUI();
  return <div className="model-search">
    <label><input type="checkbox" checked={search.all} disabled={disabled}
      onChange={event => search.setAll(event.target.checked)} />{tr('Tìm tất cả model')}</label>
    {search.all && !search.remote.length && <small role="status">
      {tr(search.failed ? 'Đang dùng danh sách có sẵn vì không tải được OpenRouter.' : 'Đang tải danh mục OpenRouter…')}
    </small>}
  </div>;
}
