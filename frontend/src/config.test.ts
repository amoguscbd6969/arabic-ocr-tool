import { describe, expect, it } from 'vitest';
import { defaults, detectPlan, plans, roles, type Config } from './config';

const config = {
  profiles: Object.fromEntries(plans.map(plan => [plan, Object.fromEntries(roles.map(([role]) => [role, `provider/${plan}-${role}`]))])),
  translation_judges: Object.fromEntries(plans.map(plan => [plan, `provider/${plan}-judge`])),
} as Config;

describe('plan and model synchronization', () => {
  it.each(plans)('recognizes all default models in the %s preset', plan => {
    expect(detectPlan(config, defaults(config, plan))).toBe(plan);
  });
  it('marks a single changed model as custom, including a hidden helper model', () => {
    expect(detectPlan(config, { ...defaults(config, 'lite'), crop_judge: 'provider/custom' })).toBe('custom');
  });
  it('recognizes the original plan when the changed model is restored', () => {
    const models = { ...defaults(config, 'high'), secondary: 'provider/custom' };
    models.secondary = config.profiles.high.secondary;
    expect(detectPlan(config, models)).toBe('high');
  });
  it('resetting a preset replaces OCR and translation judge overrides', () => {
    const custom = defaults(config, 'free');
    custom.printed = 'provider/custom';
    custom.translation_judge = 'provider/custom-judge';
    const reset = defaults(config, 'max');
    expect(detectPlan(config, reset)).toBe('max');
    expect(reset.translation_judge).toBe(config.translation_judges.max);
    expect(config.profiles.free.printed).toBe('provider/free-printed');
  });
});
