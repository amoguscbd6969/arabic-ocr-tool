import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import ModelSelect, { filterModels } from './ModelSelect';
import { freeVisionOptions, planOptions, ModelSearchToggle, useModelSearch } from './ModelSearch';
import { autoModel, type Config } from './config';

describe('plan suggestions', () => {
  const config: Config = {
    profiles: {
      lite: { printed: 'a/haiku', handwritten: 'a/haiku', secondary: 'b/seed' },
      high: { printed: 'a/haiku', secondary: 'b/seed', mark_judge: 'a/opus' },
      max: { printed: 'g/carbon' }, free: { printed: autoModel, secondary: 'local/ocr' },
    },
    translation_judges: { lite: 'a/haiku', high: 'a/haiku', max: 'g/carbon', free: 'openrouter/free' },
    model_options: [], model_catalog: [{ id: 'local/ocr', kind: 'local', roles: ['secondary'] }, { id: 'a/opus' }],
    max_upload_mb: 10, multilingual_model: 'openrouter/free', local_models_installed: true,
  };
  const remote = ['g/vision', 'g/text', 'g/vision:free'].map(id => ({
    id, architecture: { input_modalities: id === 'g/text' ? ['text'] : ['text', 'image'], output_modalities: ['text'] },
  }));
  it('starts unchecked and restricts suggestions to the current preset even after loading the catalog', () => {
    function Toggle() { return <ModelSearchToggle search={useModelSearch()} />; }
    expect(renderToStaticMarkup(<Toggle />)).not.toContain('checked');
    expect(planOptions(config, 'lite', [], false, remote).map(m => m.id)).toEqual(['a/haiku', 'b/seed']);
    expect(planOptions(config, 'high', [], false).map(m => m.id)).toEqual(['a/haiku', 'b/seed', 'a/opus']);
  });
  it('offers text-only models to translation judges and keeps the offline catalog available', () => {
    const ids = planOptions(config, 'lite', [], true, remote).map(m => m.id);
    expect(ids).toContain('g/vision');
    expect(ids).not.toContain('g/text');
    expect(planOptions(config, 'lite', [], true, remote, true).map(m => m.id)).toContain('g/text');
    expect(planOptions(config, 'lite', [], true).map(m => m.id)).toContain('a/opus');
  });
  it('keeps Free limited to free routes and local OCR', () => {
    const routes = ['x/model:free', 'g/paid'];
    expect(planOptions(config, 'free', routes, true, remote).map(m => m.id))
      .toEqual([autoModel, 'local/ocr', 'x/model:free', 'g/vision:free']);
    expect(planOptions(config, 'free', routes, false, [], true).map(m => m.id))
      .toEqual(['openrouter/free', 'x/model:free']);
  });
  it('adds tested OCR alternatives without changing the preset or judge list', () => {
    const lite = [
      'openai/gpt-6-luna', 'openai/gpt-6-luna-pro', 'google/gemini-2.5-flash-lite',
      'google/gemma-3-27b-it', 'meta/muse-ember', 'z-ai/glm-5.3-flash:tee',
    ];
    const manual = ['openai/gpt-4.1-nano'];
    const ids = [...lite, ...manual, 'google/gemini-4-carbon', 'anthropic/claude-opus-5.5', 'openai/gpt-6-astra-pro'];
    const catalog = { ...config, model_catalog: ids.map(id => ({ id })) };
    const choices = (plan: 'lite' | 'high' | 'max', all = false, judge = false) =>
      planOptions(catalog, plan, [], all, [], judge).map(item => item.id);
    expect(choices('lite')).toEqual(expect.arrayContaining(lite));
    expect(choices('high')).toEqual(expect.arrayContaining([...lite, 'google/gemini-4-carbon']));
    expect(choices('max')).toEqual(['g/carbon', 'anthropic/claude-opus-5.5', 'openai/gpt-6-astra-pro']);
    expect(choices('lite', false, true)).not.toContain(lite[0]);
    expect(choices('lite', true)).toEqual(expect.arrayContaining(manual));
    expect(choices('lite').filter(id => manual.includes(id))).toEqual([]);
    expect(config.profiles.lite.secondary).toBe('b/seed');
  });
  it('filters retired and translation-only entries out of offline OCR and fallback options', () => {
    const retired = ['thinkingmachines/inkling:free', 'inclusionai/ling-3.0-flash-vl', 'nvidia/nemotron-3-super-120b-a12b:free'];
    const catalog = [...retired, 'openrouter/free'].map(id => ({ id }));
    expect(freeVisionOptions(catalog)).toEqual([{ id: 'openrouter/free' }]);
    const options = planOptions({ ...config, model_catalog: catalog }, 'free', retired, true);
    expect(options.filter(m => retired.includes(m.id))).toEqual([]);
  });
});

const models = [{ id: 'google/gemma:free' }, { id: 'openai/model-a' }, { id: 'local/ocr', note: 'OCR cục bộ', roles: ['secondary'] }];
describe('searchable model catalog', () => {
  it('shows the entire catalog on opening, even with a selected model', () => {
    expect(filterModels(models, '')).toEqual(models);
    expect(filterModels(models, '  ')).toEqual(models);
  });
  it('matches provider, model and notes case-insensitively with multiple terms', () => {
    expect(filterModels(models, 'GOOGLE free')).toEqual([models[0]]);
    expect(filterModels(models, 'cục bộ')).toEqual([models[2]]);
    expect(filterModels(models, 'missing')).toEqual([]);
  });
  it('exposes an editable accessible combobox and a separate dropdown button', () => {
    const html = renderToStaticMarkup(<ModelSelect label="Model A" role="printed" value="openai/model-a" options={models} disabled={false}  onChange={() => {}} />);
    expect(html).toContain('role="combobox"');
    expect(html).toContain('value="openai/model-a"');
    expect(html).toContain('aria-label="Danh sách Model A"');
  });
});
