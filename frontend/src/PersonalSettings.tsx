import { useEffect, useState } from 'react';
import { ArrowDown, ArrowUp, Trash2 } from 'lucide-react';
import LocalStorageSettings from './LocalStorageSettings';
import { localUsage, localBalance } from './localData';
import { LanguageContext, localized } from './Locale';
import ModelSelect from './ModelSelect';
import { freeVisionOptions, ModelSearchToggle, planOptions, useModelSearch } from './ModelSearch';
import Scroll from './Scroll';
import { defaults, planInfo, plans, roles, type Config, type Plan, type ModelOption, type Preferences } from './config';

export { autoModel, defaultPreferences, type Preferences } from './config';

const targetLanguages = [
  ['vi', 'Tiếng Việt'],
  ['en', 'English'],
  ['fr', 'Français'],
  ['de', 'Deutsch'],
  ['es', 'Español'],
  ['it', 'Italiano'],
  ['pt', 'Português'],
  ['ru', 'Русский'],
  ['zh', '中文'],
  ['ja', '日本語'],
  ['ko', '한국어'],
  ['tr', 'Türkçe'],
  ['id', 'Bahasa Indonesia'],
] as const;

const words: Record<string, [string, string, string]> = {
  settings: ['Cài đặt cá nhân', 'Personal settings', 'الإعدادات الشخصية'],
  appearance: ['Giao diện', 'Appearance', 'المظهر'], language: ['Ngôn ngữ giao diện', 'Interface language', 'لغة الواجهة'],
  theme: ['Giao diện sáng tối', 'Color theme', 'السمة'], light: ['Sáng', 'Light', 'فاتح'], dark: ['Tối', 'Dark', 'داكن'], system: ['Theo hệ thống', 'System', 'النظام'],
  save: ['Lưu cài đặt', 'Save settings', 'حفظ الإعدادات'], defaults: ['Mặc định khi chạy', 'Run defaults', 'إعدادات التشغيل الافتراضية'],
  plan: ['Plan OCR mặc định', 'Default OCR plan', 'خطة OCR الافتراضية'], inference: ['Suy đoán theo ngữ cảnh', 'Contextual inference', 'الاستنتاج من السياق'],
  evolution: ['Evolutionary prompting', 'Evolutionary prompting', 'التحسين التطوري'],
  models: ['Model mặc định theo plan', 'Default models by plan', 'النماذج الافتراضية لكل خطة'],
  reset: ['Khôi phục plan gốc', 'Reset this plan', 'استعادة الخطة'],
  fallback: ['Free models · Auto', 'Free models · Auto', 'النماذج المجانية · تلقائي'],
  fallbackHelp: ['Dùng lựa chọn Free models · Auto ở một vai trò OCR để thử lần lượt các model bên dưới. Chỉ nhận model miễn phí. Khi các route online đều lỗi, Free chuyển sang CRNN-CTC và Nuqta.', 'Choose Free models · Auto for an OCR role to try these models in order. Only free models are allowed. When online routes fail, Free falls back to CRNN-CTC and Nuqta.', 'اختر النماذج المجانية التلقائية لدور OCR لتجربة النماذج بالترتيب. عند فشل المسارات البعيدة تستخدم الخطة المجانية CRNN-CTC وNuqta.'],
  add: ['Thêm fallback', 'Add fallback', 'إضافة بديل'], translation: ['Dịch thuật', 'Translation', 'الترجمة'],
  translationModel: ['Model dịch đa ngôn ngữ', 'Multilingual translation model', 'نموذج الترجمة متعدد اللغات'],
  translationPlan: ['Profile judge dịch', 'Translation judge profile', 'خطة تحكيم الترجمة'],
  pipeline: ['Pipeline dịch mặc định', 'Default translation pipeline', 'مسار الترجمة الافتراضي'],
  verified: ['Verified · local + multilingual + judge', 'Verified · local + multilingual + judge', 'التحقق · محلي ومتعدد اللغات وتحكيم'],
  fast: ['Fast · local, không gọi API dịch', 'Fast · local, no translation API', 'سريع · محلي دون API للترجمة'],
  target: ['Ngôn ngữ dịch mặc định', 'Default translation language', 'لغة الترجمة الافتراضية'],
  fastHelp: ['Fast cần tắt suy đoán theo ngữ cảnh. Model đa ngôn ngữ chỉ dùng trong Verified; tuyến dịch local do pipeline chọn theo ngôn ngữ.', 'Fast requires contextual inference off. The multilingual model is used in Verified; local translation routes are selected by target language.', 'يتطلب المسار السريع تعطيل الاستنتاج من السياق. يُستخدم النموذج متعدد اللغات في مسار التحقق.'],
  cost: ['Chi phí và số dư', 'Costs and balance', 'التكاليف والرصيد'],
  showCost: ['Hiển thị chi phí từng tác vụ', 'Show task costs', 'عرض تكلفة المهمة'], showBalance: ['Hiển thị thông tin số dư key', 'Show key budget information', 'عرض ميزانية المفتاح'],
  refresh: ['Làm mới', 'Refresh', 'تحديث'], estimated: ['Chi phí ước tính', 'Estimated cost', 'التكلفة المقدرة'],
  reported: ['Chi phí provider báo cáo', 'Provider-reported cost', 'التكلفة المبلّغ عنها'],
  remaining: ['Hạn mức key còn lại', 'Remaining key budget', 'ميزانية المفتاح المتبقية'], used: ['Key đã sử dụng', 'Key usage', 'استخدام المفتاح'],
  unavailable: ['Không có thông tin', 'Unavailable', 'غير متاح'],
  budgetHelp: ['Thông tin từ key đang chọn, có thể khác số dư toàn tài khoản. Chi phí chỉ cộng các tác vụ còn trong lịch sử; số ước tính và số provider báo cáo là hai phép đo riêng.', 'Information belongs to the selected key and may differ from account credits. Costs cover retained history; estimates and provider-reported values are separate measurements.', 'المعلومات تخص المفتاح المحدد وقد تختلف عن رصيد الحساب. تشمل التكاليف المهام المحتفظ بها فقط؛ التقديرات والقيم المبلّغ عنها قياسان منفصلان.'],
  ocr: ['Nhận dạng OCR', 'OCR recognition', 'التعرف الضوئي'], ocr_translate: ['OCR + Dịch', 'OCR + Translate', 'OCR والترجمة'],
  translate: ['Dịch văn bản', 'Translate text', 'ترجمة النص'], evaluate_ocr: ['Đánh giá OCR', 'Evaluate OCR', 'تقييم OCR'],
  evaluate_translation: ['Đánh giá bản dịch', 'Evaluate translation', 'تقييم الترجمة'], keys: ['Quản lý API key', 'API keys', 'مفاتيح API'],
  tools: ['CÔNG CỤ', 'TOOLS', 'الأدوات'], help: ['Hướng dẫn sử dụng', 'Help', 'المساعدة'],
};
export function uiText(language: Preferences['language'], key: string): string {
  return words[key]?.[language === 'en' ? 1 : language === 'ar' ? 2 : 0] ?? key;
}
export function personalizedConfig(config: Config, preferences: Preferences): Config {
  const result = { ...config, profiles: { ...config.profiles }, translation_judges: { ...config.translation_judges } };
  for (const plan of plans) {
    const { translation_judge, ...models } = preferences.plan_models[plan] ?? {};
    result.profiles[plan] = { ...config.profiles[plan], ...models };
    if (translation_judge) result.translation_judges[plan] = translation_judge;
  }
  return result;
}
type Usage = { jobs: number; calls: number; estimated_cost_usd: number; reported_cost_usd: number; reported_jobs: number };
type Balance = { key_id: string; limit_remaining: number | null; usage: number | null; checked_at: number };
const money = (value: number | null | undefined) => typeof value === 'number' ? `$${value.toFixed(6)}` : '—';

export default function PersonalSettings({ config, preferences, saving, onSave }: { config: Config; preferences: Preferences; saving: boolean; onSave: (value: Preferences) => Promise<void> }) {
  const [draft, setDraft] = useState(preferences);
  const [plan, setPlan] = useState<Plan>('lite');
  const [usage, setUsage] = useState<Usage>();
  const [balance, setBalance] = useState<Balance>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  useEffect(() => { setDraft(preferences); }, [preferences]);
  useEffect(() => { void localUsage().then(setUsage).catch(err => setError(String(err))); }, []);
  const t = (key: string) => uiText(draft.language, key);
  const tr = (text: string) => localized(draft.language, text);
  const dirty = JSON.stringify(draft) !== JSON.stringify(preferences);
  const change = <K extends keyof Preferences>(key: K, value: Preferences[K]) => setDraft(current => ({ ...current, [key]: value }));
  const options: ModelOption[] = config.model_catalog ?? config.model_options.map(id => ({ id }));
  const freeOptions = options.filter(option => option.id.endsWith(':free') || option.id === 'openrouter/free');
  const fallbackOptions = freeVisionOptions(options);
  const modelDefaults = { ...defaults(config, plan), ...draft.plan_models[plan] };
  const search = useModelSearch();
  const ocrOptions = planOptions(config, plan, draft.free_fallback_models, search.all, search.remote);
  const judgeOptions = planOptions(config, plan, draft.free_fallback_models, search.all, search.remote, true);
  const primaryRoles: readonly (readonly [string, string, string])[] = [...roles.slice(0, 6), ['translation_judge', 'Translation judge', '']];
  const helperRoles: readonly (readonly [string, string, string])[] = roles.slice(6);
  function move(index: number, direction: number) {
    const list = [...draft.free_fallback_models];
    [list[index], list[index + direction]] = [list[index + direction], list[index]];
    change('free_fallback_models', list);
  }
  async function refreshBalance() {
    setLoading(true); setError(''); setBalance(undefined);
    try { setBalance(await localBalance()); setUsage(await localUsage()); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setLoading(false); }
  }
  return <LanguageContext.Provider value={draft.language}>
    <section className="personal-settings-page" aria-label={t('settings')}>
      <header className="personal-heading personal-settings-header">
        <div className="personal-header-main">
          <h2>{t('settings')}</h2>
          <nav className="personal-nav" aria-label={t('settings')}>
            <a href="#settings-general">{tr('Chung')}</a>
            <a href="#settings-translation">{t('translation')}</a>
            <a href="#settings-models">{tr('Mô hình & Dự phòng')}</a>
            <a href="#settings-data">{tr('Chi phí & Dữ liệu')}</a>
          </nav>
        </div>
        <div className="personal-header-actions">
          {dirty && <>
            <span className="unsaved-badge">{tr('Chưa lưu thay đổi')}</span>
            <button type="button" className="button secondary" disabled={saving} onClick={() => setDraft(preferences)}>{tr('Hủy thay đổi')}</button>
          </>}
          <button type="button" className="button primary" disabled={saving} onClick={() => void onSave(draft)}>{t('save')}</button>
        </div>
      </header>
      <Scroll label={t('settings')} className="personal-settings-scroll">
        <div className="personal-settings-container">
          <div id="settings-general" className="personal-group">
            <h3 className="personal-group-title">{tr('Chung')}</h3>
            <div className="personal-settings-grid">
              <section className="preference-section">
                <h3>{t('appearance')}</h3>
                <label>{t('language')}
                  <select value={draft.language} onChange={e => change('language', e.target.value as Preferences['language'])}>
                    <option value="vi">Tiếng Việt</option>
                    <option value="en">English</option>
                    <option value="ar">العربية</option>
                  </select>
                </label>
                <label>{t('theme')}
                  <select value={draft.theme} onChange={e => change('theme', e.target.value as Preferences['theme'])}>
                    {['system', 'light', 'dark'].map(value => <option key={value} value={value}>{t(value)}</option>)}
                  </select>
                </label>
              </section>
              <section className="preference-section">
                <h3>{t('defaults')}</h3>
                <label>{t('plan')}
                  <select value={draft.default_plan} onChange={e => change('default_plan', e.target.value as Plan)}>
                    {plans.map(value => <option key={value} value={value}>{planInfo[value].name}</option>)}
                  </select>
                </label>
                <label className="preference-check">
                  <input type="checkbox" checked={draft.infer_unclear} onChange={e => setDraft({ ...draft, infer_unclear: e.target.checked, translation_mode: e.target.checked ? 'verified' : draft.translation_mode })} />
                  <span>{t('inference')}</span>
                </label>
                <label className="preference-check">
                  <input type="checkbox" checked={draft.evolution} onChange={e => change('evolution', e.target.checked)} />
                  <span>{t('evolution')}</span>
                </label>
              </section>
            </div>
          </div>

          <div id="settings-translation" className="personal-group">
            <h3 className="personal-group-title">{t('translation')}</h3>
            <section className="preference-section preference-wide">
              <h3>{t('translation')}</h3>
              <div className="preference-form-grid">
                <label>{t('target')}
                  <select value={draft.target} onChange={e => change('target', e.target.value)}>
                    {targetLanguages.map(([code, name]) => <option key={code} value={code}>{name} ({code})</option>)}
                  </select>
                </label>
                <label>{t('pipeline')}
                  <select value={draft.translation_mode} onChange={e => change('translation_mode', e.target.value as 'verified' | 'fast')}>
                    <option value="verified">{t('verified')}</option>
                    <option value="fast" disabled={draft.infer_unclear}>{t('fast')}</option>
                  </select>
                </label>
                <label>{t('translationPlan')}
                  <select value={draft.translation_profile} onChange={e => change('translation_profile', e.target.value as Plan)}>
                    {plans.map(value => <option key={value} value={value}>{planInfo[value].name}</option>)}
                  </select>
                </label>
                <label>{t('translationModel')}
                  <ModelSelect label={t('translationModel')} role="translation_judge" value={draft.translation_model} options={freeOptions} onChange={value => change('translation_model', value)} />
                </label>
              </div>
              <p>{t('fastHelp')}</p>
            </section>
          </div>

          <div id="settings-models" className="personal-group">
            <h3 className="personal-group-title">{tr('Mô hình & Dự phòng')}</h3>
            <section className="preference-section preference-wide">
              <div className="personal-heading">
                <h3>{t('models')}</h3>
                <button type="button" className="text-button" onClick={() => { const next = { ...draft.plan_models }; delete next[plan]; change('plan_models', next); }}>{t('reset')}</button>
              </div>
              <div className="preference-plan-bar">
                <div className="plan-picker">
                  {plans.map(value => <button type="button" key={value} className={plan === value ? 'selected' : ''} onClick={() => setPlan(value)}>{planInfo[value].name}</button>)}
                </div>
                <ModelSearchToggle search={search} disabled={saving} />
              </div>
              <h4 className="preference-subheading">{tr('Mô hình chính')}</h4>
              <div className="preference-model-grid">
                {primaryRoles.map(([role, label]) => <label key={role}>{label}<ModelSelect label={`${plan} ${label}`} role={role} value={modelDefaults[role] ?? ''} restrict options={role === 'translation_judge' ? judgeOptions : ocrOptions} onChange={value => change('plan_models', { ...draft.plan_models, [plan]: { ...draft.plan_models[plan], [role]: value } })} /></label>)}
              </div>
              <h4 className="preference-subheading">{tr('Mô hình bổ trợ')}</h4>
              <div className="preference-model-grid">
                {helperRoles.map(([role, label]) => <label key={role}>{label}<ModelSelect label={`${plan} ${label}`} role={role} value={modelDefaults[role] ?? ''} restrict options={ocrOptions} onChange={value => change('plan_models', { ...draft.plan_models, [plan]: { ...draft.plan_models[plan], [role]: value } })} /></label>)}
              </div>
            </section>

            <section className="preference-section preference-wide">
              <h3>{t('fallback')}</h3>
              <p>{t('fallbackHelp')}</p>
              <div className="fallback-list">
                {draft.free_fallback_models.map((model, index) => <div className="fallback-row" key={index}>
                  <span className="fallback-index">{index + 1}</span>
                  <ModelSelect label={`Fallback ${index + 1}`} role="printed" value={model} options={fallbackOptions} onChange={value => change('free_fallback_models', draft.free_fallback_models.map((item, i) => i === index ? value : item))} />
                  <button type="button" className="icon-button" aria-label="Move up" disabled={index === 0} onClick={() => move(index, -1)}><ArrowUp size={15} /></button>
                  <button type="button" className="icon-button" aria-label="Move down" disabled={index === draft.free_fallback_models.length - 1} onClick={() => move(index, 1)}><ArrowDown size={15} /></button>
                  <button type="button" className="icon-button" aria-label="Remove fallback" disabled={draft.free_fallback_models.length === 1} onClick={() => change('free_fallback_models', draft.free_fallback_models.filter((_, i) => i !== index))}><Trash2 size={15} /></button>
                </div>)}
              </div>
              <button type="button" className="button secondary fallback-add" disabled={draft.free_fallback_models.length >= 8 || !fallbackOptions.some(item => !draft.free_fallback_models.includes(item.id))} onClick={() => { const next = fallbackOptions.find(item => !draft.free_fallback_models.includes(item.id)); if (next) change('free_fallback_models', [...draft.free_fallback_models, next.id]); }}>{t('add')}</button>
            </section>
          </div>

          <div id="settings-data" className="personal-group">
            <h3 className="personal-group-title">{tr('Chi phí & Dữ liệu')}</h3>
            <section className="preference-section preference-wide">
              <h3>{t('cost')}</h3>
              <div className="preference-subgrid">
                <div className="preference-subpanel">
                  <h4>{tr('Chi phí lịch sử')}</h4>
                  <label className="preference-check">
                    <input type="checkbox" checked={draft.show_cost} onChange={e => change('show_cost', e.target.checked)} />
                    <span>{t('showCost')}</span>
                  </label>
                  {draft.show_cost && <dl className="account-metrics">
                    <dt>{t('estimated')}</dt><dd>{money(usage?.estimated_cost_usd)}</dd>
                    <dt>{t('reported')}</dt><dd>{usage?.reported_jobs ? money(usage.reported_cost_usd) : '—'}</dd>
                    <dt>API calls</dt><dd>{usage?.calls ?? '—'}</dd>
                  </dl>}
                </div>
                <div className="preference-subpanel">
                  <div className="personal-heading subpanel-heading">
                    <h4>{tr('Số dư OpenRouter')}</h4>
                    {draft.show_balance && <button type="button" className="button secondary" disabled={loading} onClick={() => void refreshBalance()}>{t('refresh')}</button>}
                  </div>
                  <label className="preference-check">
                    <input type="checkbox" checked={draft.show_balance} onChange={e => change('show_balance', e.target.checked)} />
                    <span>{t('showBalance')}</span>
                  </label>
                  {draft.show_balance && <dl className="account-metrics">
                    <dt>{t('remaining')}</dt><dd>{money(balance?.limit_remaining)}</dd>
                    <dt>{t('used')}</dt><dd>{money(balance?.usage)}</dd>
                  </dl>}
                </div>
              </div>
              <p>{t('budgetHelp')}</p>
              {error && <p className="notice error" role="alert">{error}</p>}
            </section>
            <LocalStorageSettings />
          </div>
        </div>
      </Scroll>
    </section>
  </LanguageContext.Provider>;
}
