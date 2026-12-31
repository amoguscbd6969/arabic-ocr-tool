import { existsSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { LanguageContext } from './Locale';
import PreprocessPicker, { defaultMethod, storedMethod } from './PreprocessPicker';

it('restores the chosen image filter and uses classic for older history', () => {
  expect(defaultMethod).toBe('paper');
  expect(storedMethod(undefined)).toBe('classic');
  expect(storedMethod('bogus')).toBe('classic');
  expect(storedMethod('color')).toBe('color');
});

it('shows each preset with real local print and handwriting examples', () => {
  for (const method of ['paper', 'classic', 'color'] as const) {
    const html = renderToStaticMarkup(<LanguageContext.Provider value="en">
      <PreprocessPicker value={method} onChange={() => {}} disabled />
    </LanguageContext.Provider>);
    expect(html).toContain('Image preprocessing');
    expect(html.match(/type="radio"/g)).toHaveLength(3);
    expect(html).toContain(`/preprocess/sample_1-${method}.webp`);
    for (const sample of [1, 2]) {
      expect(existsSync(`public/preprocess/sample_${sample}-${method}.webp`)).toBe(true);
    }
  }
});
