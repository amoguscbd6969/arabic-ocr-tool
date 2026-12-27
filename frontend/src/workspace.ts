import type { Mode } from './config';

export type OutputTab = 'text' | 'translation' | 'report' | 'comparison' | 'json' | 'logs';
export type Output = { name: string; text: string; translation: string; evaluation?: Record<string, unknown> };
export type Job = {
  id: string; status: string; mode?: Mode; created?: number; localFiles?: File[]; editedOutput?: string; editedTranslation?: string;
  input?: { options: { source_text?: string; candidate_text?: string; reference_text?: string; [key: string]: unknown }; files: Record<string, string> };
  result?: { outputs?: Output[]; reports?: unknown[]; usage?: { total: { calls: number; reported_cost_usd: number | null; estimated_cost_usd: number; estimate_is_partial: boolean } }; error?: string; logs?: string };
};
export interface Workspace {
  files: File[];
  selectedFile: number;
  source: string;
  candidate: string;
  reference: string;
  job?: Job;
  output: string;
  translation: string;
  tab: OutputTab;
  errors?: string[];
}
type WorkspaceUI = {
  inputTitle: string;
  tabs: { id: OutputTab; label: string }[];
  emptyTitle: string;
  emptyDescription: string;
};
const logs = { id: 'logs', label: 'Nhật ký' } as const;
const evaluationTabs = [{ id: 'report', label: 'Kết quả đánh giá' }, { id: 'comparison', label: 'Đối chiếu' }, { id: 'json', label: 'JSON' }, logs] as WorkspaceUI['tabs'];
export const workspaceUI: Record<Mode, WorkspaceUI> = {
  ocr: {
    inputTitle: 'Tài liệu cần nhận dạng',
    tabs: [{ id: 'text', label: 'Văn bản OCR' }, { id: 'report', label: 'Báo cáo OCR' }, logs],
    emptyTitle: 'Văn bản OCR sẽ xuất hiện tại đây',
    emptyDescription: 'Tải tài liệu lên và chạy nhận dạng để trích xuất văn bản tiếng Ả Rập.',
  },
  ocr_translate: {
    inputTitle: 'Tài liệu cần OCR và dịch',
    tabs: [{ id: 'translation', label: 'Bản dịch' }, { id: 'text', label: 'Văn bản OCR' }, { id: 'report', label: 'Báo cáo xử lý' }, logs],
    emptyTitle: 'Bản dịch tài liệu sẽ xuất hiện tại đây',
    emptyDescription: 'Pipeline sẽ nhận dạng tiếng Ả Rập rồi dịch sang ngôn ngữ đích.',
  },
  translate: {
    inputTitle: 'Văn bản cần dịch',
    tabs: [{ id: 'translation', label: 'Bản dịch' }, { id: 'report', label: 'Báo cáo dịch' }, logs],
    emptyTitle: 'Bản dịch sẽ xuất hiện tại đây',
    emptyDescription: 'Nhập văn bản tiếng Ả Rập ở phía trên, chọn ngôn ngữ đích rồi nhấn Dịch văn bản.',
  },
  evaluate_ocr: {
    inputTitle: 'Ảnh gốc và bản OCR cần đánh giá',
    tabs: evaluationTabs,
    emptyTitle: 'Kết quả đánh giá OCR sẽ xuất hiện tại đây',
    emptyDescription: 'Thêm ảnh gốc và bản OCR ở phía trên. Có thể thêm bản chuẩn để tính WER/CER chính xác.',
  },
  evaluate_translation: {
    inputTitle: 'Văn bản gốc và bản dịch cần đánh giá',
    tabs: evaluationTabs,
    emptyTitle: 'Kết quả đánh giá bản dịch sẽ xuất hiện tại đây',
    emptyDescription: 'Nhập văn bản tiếng Ả Rập và bản dịch ở phía trên để đánh giá độ trung thành, đầy đủ và các lỗi.',
  },
};
export const defaultTab = (mode: Mode): OutputTab => workspaceUI[mode].tabs[0].id;
export function createWorkspace(mode: Mode): Workspace {
  return { files: [], selectedFile: 0, source: '', candidate: '', reference: '', output: '', translation: '', tab: defaultTab(mode) };
}
export function createWorkspaces(): Record<Mode, Workspace> {
  return Object.fromEntries(Object.keys(workspaceUI).map(mode => [mode, createWorkspace(mode as Mode)])) as Record<Mode, Workspace>;
}
export function withResult(workspace: Workspace, result: Job): Workspace {
  const items = result.result?.outputs ?? [];
  const join = (key: 'text' | 'translation') => items.map(item => item[key] ? `${items.length > 1 ? `── ${item.name} ──\n\n` : ''}${item[key]}` : '').filter(Boolean).join('\n\n');
  return { ...workspace, job: result, output: result.editedOutput ?? join('text'), translation: result.editedTranslation ?? join('translation'), tab: result.result?.error ? 'report' : defaultTab(result.mode ?? 'ocr') };
}
export function resultReport(job?: Job, errors: string[] = []) {
  const allErrors = [...new Set([...errors, ...(job?.result?.error ? [job.result.error] : [])])];
  return job?.result || allErrors.length ? { status: job?.status, errors: allErrors, evaluations: job?.result?.outputs?.flatMap(item => item.evaluation ? [item.evaluation] : []), reports: job?.result?.reports, usage: job?.result?.usage } : {};
}
export function exportText(workspace: Workspace): string {
  const { tab, job, output, translation } = workspace;
  if (tab === 'text') return output;
  if (tab === 'translation') return translation;
  if (tab === 'logs') return job?.result?.logs ?? '';
  if (tab === 'comparison') return job?.result?.outputs?.map(item => `${item.name}\n\n${item.text}\n\n${item.translation || ((item.evaluation?.final_lines as string[] | undefined)?.join('\n') ?? '')}`).join('\n\n') ?? '';
  return job?.result || workspace.errors?.length ? JSON.stringify(resultReport(job, workspace.errors), null, 2) : '';
}
