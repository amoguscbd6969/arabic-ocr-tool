export type Plan = 'free' | 'lite' | 'high' | 'max';
export type Mode = 'ocr' | 'ocr_translate' | 'translate' | 'evaluate_ocr' | 'evaluate_translation';
export type Models = Record<string, string>;
export type ModelOption = { id: string; kind?: string; roles?: string[]; note?: string };
export interface Config {
  profiles: Record<Plan, Models>;
  translation_judges: Record<Plan, string>;
  multilingual_model: string;
  model_options: string[];
  model_catalog?: ModelOption[];
  local_models_installed: boolean;
  max_upload_mb: number;
  free_fallback_models?: string[];
}
export const plans: Plan[] = ['free', 'lite', 'high', 'max'];
export const planInfo: Record<Plan, { name: string; description: string }> = {
  free: { name: 'Free', description: 'Model miễn phí + OCR cục bộ' },
  lite: { name: 'Lite', description: 'Cân bằng tốc độ và chi phí' },
  high: { name: 'High', description: 'Kiểm tra kỹ tài liệu phức tạp' },
  max: { name: 'Max', description: 'Chất lượng cao nhất của pipeline' },
};
export const roles = [
  ['printed', 'Model A', 'Nhận dạng chính'],
  ['secondary', 'Model B', 'Đọc độc lập để đối chiếu'],
  ['handwritten', 'Hard case', 'Chữ viết tay & tài liệu khó'],
  ['mark_blind', 'Blind pass', 'Đọc lại không xem kết quả cũ'],
  ['mark_forensic', 'Forensic pass', 'Kiểm tra tên, số và dấu'],
  ['mark_judge', 'Final judge', 'Đánh giá & chọn kết quả'],
  ['classifier', 'Classifier', 'Phân loại tài liệu'],
  ['recheck', 'Recheck', 'Kiểm tra dòng bất đồng'],
  ['crop', 'Crop OCR', 'Đọc từng vùng tài liệu'],
  ['crop_judge', 'Crop judge', 'Đối chiếu vùng và toàn trang'],
] as const;
export function defaults(config: Config, plan: Plan): Models {
  return { ...config.profiles[plan], translation_judge: config.translation_judges[plan] };
}
export function detectPlan(config: Config, models: Models): Plan | 'custom' {
  return plans.find(plan => Object.entries(config.profiles[plan]).every(([role, model]) => models[role] === model)) ?? 'custom';
}
export function shortModel(model: string) {
  if (model.includes('Nuqta')) return 'Nuqta 0.8B · Local';
  return model.split('/').pop()?.replaceAll('-', ' ') ?? model;
}

export type Preferences = {
  language: 'vi' | 'en' | 'ar'; theme: 'light' | 'dark' | 'system'; default_plan: Plan;
  plan_models: Partial<Record<Plan, Models>>; free_fallback_models: string[];
  translation_model: string; translation_profile: Plan; translation_mode: 'verified' | 'fast'; target: string;
  infer_unclear: boolean; evolution: boolean; show_cost: boolean; show_balance: boolean;
};
export const autoModel = 'app/free-auto';
export const defaultPreferences: Preferences = {
  language: 'vi', theme: 'system', default_plan: 'lite', plan_models: {},
  free_fallback_models: ['nvidia/nemotron-3.5-super-vl:free', 'google/gemma-4-31b-it:free', 'openrouter/free'],
  translation_model: 'nvidia/nemotron-3-super-120b-a12b:free', translation_profile: 'free',
  translation_mode: 'verified', target: 'vi', infer_unclear: true, evolution: true, show_cost: true, show_balance: true,
};
