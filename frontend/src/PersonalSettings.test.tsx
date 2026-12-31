import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import PersonalSettings, { defaultPreferences, personalizedConfig, uiText } from './PersonalSettings';
import { defaults, plans, roles, type Config } from './config';
import { LanguageContext } from './Locale';
import WorkspaceInput from './WorkspaceInput';
import { createWorkspace } from './workspace';

const config = {
  profiles: Object.fromEntries(plans.map(plan => [plan, Object.fromEntries(roles.map(([role]) => [role, `provider/${plan}-${role}`]))])),
  translation_judges: Object.fromEntries(plans.map(plan => [plan, 'openrouter/free'])),
  model_options: ['openrouter/free'],
} as Config;

describe('personal defaults', () => {
  it('overrides one plan and preserves application presets', () => {
    const preferences = { ...defaultPreferences, plan_models: { lite: { secondary: 'provider/custom', translation_judge: 'provider/judge' } } };
    const personalized = personalizedConfig(config, preferences);
    expect(defaults(personalized, 'lite').secondary).toBe('provider/custom');
    expect(defaults(personalized, 'lite').translation_judge).toBe('provider/judge');
    expect(defaults(personalized, 'high')).toEqual(defaults(config, 'high'));
    expect(config.profiles.lite.secondary).toBe('provider/lite-secondary');
  });
  it('renders localized settings and disables local fast mode while inference is on', () => {
    const html = renderToStaticMarkup(<PersonalSettings config={config} preferences={{ ...defaultPreferences, language: 'en' }} saving={false} onSave={async () => {}} />);
    expect(html).toContain('Personal settings');
    expect(html).toContain('Free models');
    expect(html).toMatch(/<option value="fast" disabled=""/);
    expect(html).toContain('Data on this device');
    expect(html).toContain('Export encrypted backup');
    for (const anchor of ['#settings-general', '#settings-translation', '#settings-models', '#settings-data']) {
      expect(html).toContain(`href="${anchor}"`);
    }
    for (const label of ['Free', 'Lite', 'High', 'Max']) {
      expect(html).toContain(`>${label}</button>`);
    }
    expect(uiText('ar', 'settings')).toBe('الإعدادات الشخصية');
  });
  it('localizes the input workspace without translating submitted text', () => {
    const workspace = { ...createWorkspace('translate'), source: 'نص أصلي' };
    const noop = () => {};
    const html = renderToStaticMarkup(<LanguageContext.Provider value="en"><WorkspaceInput mode="translate" workspace={workspace} preview="" busy={false} sourceChanged={noop} candidateChanged={noop} referenceChanged={noop} filesAdded={noop} fileRemoved={noop} fileSelected={noop} importText={async () => {}} /></LanguageContext.Provider>);
    expect(html).toContain('Text to translate');
    expect(html).toContain('نص أصلي');
  });
});
