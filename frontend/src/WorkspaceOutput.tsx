import { useUI } from './Locale';
import { ArrowDownToLine, Check, ClipboardCheck, Copy, FileText, Languages, LoaderCircle, Terminal } from 'lucide-react';
import type { Mode } from './config';
import Report from './Report';
import { resultReport, workspaceUI, type OutputTab, type Workspace } from './workspace';

type Props = { showCost?: boolean; mode: Mode; workspace: Workspace; busy: boolean; elapsed: number; onTab: (tab: OutputTab) => void; onText: (text: string) => void; onTranslation: (text: string) => void; copy: () => void; download: () => void };
const icons = { text: FileText, translation: Languages, report: ClipboardCheck, comparison: FileText, json: FileText, logs: Terminal };

export default function WorkspaceOutput({ showCost = true, mode, workspace, busy, elapsed, onTab, onText, onTranslation, copy, download }: Props) {
  const t = useUI();
  const { tab, job, output, translation } = workspace;
  const ui = workspaceUI[mode];
  const hasResult = job?.mode === mode && !!job?.result;
  const text = tab === 'translation' ? translation : output;
  const successful = hasResult && !job?.result?.error;
  const evaluation = mode.startsWith('evaluate');
  const item = job?.result?.outputs?.[0];
  const errors = [...new Set([...(workspace.errors ?? []), ...(hasResult && job?.result?.error ? [job.result.error] : [])])];
  const json = JSON.stringify(resultReport(hasResult ? job : undefined, errors), null, 2);
  const canExport = (tab === 'report' || tab === 'json') && (hasResult || errors.length > 0) || successful && (tab === 'text' || tab === 'translation' ? !!text : true) || hasResult && tab === 'logs' && !!job?.result?.logs;
  function content() {
    if ((tab === 'report' || tab === 'json') && errors.length > 0) return <div className="failure-report"><h3>{t("Báo cáo lỗi")}</h3>{errors.map((error, index) => <pre key={index}>{error}</pre>)}{tab === 'json' && <pre className="report-text">{json}</pre>}<p>{t("Có thể sao chép hoặc tải báo cáo. Chi tiết xử lý nằm trong tab Nhật ký nếu có.")}</p></div>;
    if (busy) return <div className="output-empty processing"><LoaderCircle className="spin" size={26} strokeWidth={1.5} /><h3>{evaluation ? t("Đang đánh giá và đối chiếu…") : mode === 'translate' ? t("Đang dịch văn bản…") : t("Đang xử lý tài liệu…")}</h3><p>{evaluation ? t("Kiểm tra độ trung thành, tính đầy đủ và các lỗi trong văn bản.") : mode === 'translate' ? t("Dịch từ tiếng Ả Rập sang ngôn ngữ đích đã chọn.") : t("Các model đang đọc và đối chiếu kết quả.")}</p><span className="empty-hint">{elapsed}{t("s · Có thể mất vài phút")}</span></div>;
    if (hasResult && tab === 'logs') return <pre className="report-text">{job?.result?.logs || t("Chưa có nhật ký.")}</pre>;
    if (successful) {
      if (tab === 'text' || tab === 'translation') return <textarea className="result-text" aria-label={tab === 'text' ? t("Kết quả OCR có thể chỉnh sửa") : t("Bản dịch có thể chỉnh sửa")} dir="auto" value={text} onChange={event => tab === 'text' ? onText(event.target.value) : onTranslation(event.target.value)} />;
      if (tab === 'json') return <pre className="report-text">{json}</pre>;
      if (tab === 'comparison') {
        const improved = Array.isArray(item?.evaluation?.final_lines) ? item.evaluation.final_lines.join('\n') : '';
        return <div className="comparison-grid"><article><h3>{mode === 'evaluate_ocr' ? t("Bản OCR đã nộp") : t("Văn bản gốc tiếng Ả Rập")}</h3><pre dir="auto">{item?.text}</pre></article><article><h3>{mode === 'evaluate_ocr' ? t("Bản OCR sau kiểm chứng") : t("Bản dịch đã nộp")}</h3><pre dir="auto">{mode === 'evaluate_ocr' ? improved || t("Không có bản hiệu chỉnh trong báo cáo này.") : item?.translation}</pre></article></div>;
      }
      if (evaluation) return <Report evaluations={job?.result?.outputs?.flatMap(entry => entry.evaluation ? [entry.evaluation] : []) ?? []} />;
      return <pre className="report-text">{json}</pre>;
    }
    return <div className="output-empty">{evaluation ? <ClipboardCheck size={29} strokeWidth={1.2} /> : mode === 'translate' || mode === 'ocr_translate' ? <Languages size={29} strokeWidth={1.2} /> : <FileText size={29} strokeWidth={1.2} />}<h3>{job?.status === 'failed' ? t("Tác vụ chưa hoàn thành") : job?.status === 'cancelled' ? t("Đã dừng tác vụ") : t(ui.emptyTitle)}</h3><p>{job?.status === 'failed' ? t("Kiểm tra thông báo lỗi hoặc mở tab Nhật ký.") : t(ui.emptyDescription)}</p><span className="empty-hint">{evaluation ? t("Điểm đánh giá từ model là ước lượng; WER/CER chính xác cần bản chuẩn.") : t("Văn bản có thể chỉnh sửa, sao chép và tải xuống.")}</span></div>;
  }
  return <section className="output-panel" aria-busy={busy} aria-label={evaluation ? t("Kết quả đánh giá") : t("Kết quả")}><div className="output-heading"><div className="output-tabs" role="tablist" aria-label={t("Kết quả xử lý")}>{ui.tabs.map(entry => { const Icon = icons[entry.id]; return <button key={entry.id} id={`tab-${entry.id}`} role="tab" aria-selected={tab === entry.id} aria-controls="output-content" className={tab === entry.id ? 'selected' : ''} onClick={() => onTab(entry.id)}><Icon size={14} />{t(entry.label)}</button>; })}</div><div className="output-actions"><button className="icon-button" aria-label={t("Sao chép kết quả")} title={t("Sao chép")} disabled={!canExport} onClick={copy}><Copy size={16} /></button><button className="icon-button" aria-label={t("Tải kết quả")} title={t("Tải xuống")} disabled={!canExport} onClick={download}><ArrowDownToLine size={16} /></button></div></div><div id="output-content" role="tabpanel" aria-labelledby={`tab-${tab}`}>{content()}</div>{showCost && successful && job?.result?.usage && <div className="task-cost-summary">Estimated ${job.result.usage.total.estimated_cost_usd.toFixed(6)}{job.result.usage.total.estimate_is_partial ? ' (partial)' : ''} · Reported {job.result.usage.total.reported_cost_usd == null ? '—' : '$' + job.result.usage.total.reported_cost_usd.toFixed(6)}</div>}<div className="output-status"><span>{successful ? <><Check size={12} />{t("Đã xử lý")}</> : errors.length ? t("Có lỗi · xem báo cáo") : busy ? t("Đang xử lý") : t("Sẵn sàng")}</span><span>{successful ? `${job?.result?.usage?.total.calls ?? 0} API calls` : evaluation ? t("Đánh giá độc lập") : 'UTF-8'}{!evaluation && <><span>·</span>{text.length.toLocaleString()} {t("ký tự")}</>}</span></div></section>;
}
