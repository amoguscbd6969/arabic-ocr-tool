import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import ModelSelect, { filterModels } from './ModelSelect';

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
