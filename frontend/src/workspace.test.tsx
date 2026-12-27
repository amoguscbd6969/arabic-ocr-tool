import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import WorkspaceInput from './WorkspaceInput';
import WorkspaceOutput from './WorkspaceOutput';
import { createWorkspace, createWorkspaces, defaultTab, exportText, withResult, type Job } from './workspace';
import type { Mode } from './config';

const noop = () => {};
function input(mode: Mode) {
  return renderToStaticMarkup(<WorkspaceInput mode={mode} workspace={createWorkspace(mode)} busy={false} preview="" sourceChanged={noop} candidateChanged={noop} referenceChanged={noop} filesAdded={noop} fileRemoved={noop} fileSelected={noop} importText={async () => {}} />);
}
function output(mode: Mode, job?: Job) {
  return renderToStaticMarkup(<WorkspaceOutput mode={mode} workspace={{ ...createWorkspace(mode), job, output: 'OLD OCR RESULT' }} busy={false} elapsed={0} onTab={noop} onText={noop} onTranslation={noop} copy={noop} download={noop} />);
}

describe('workspace follows the selected task', () => {
  it('opens failed jobs in the report and retains errors in report exports', () => {
    const workspace = withResult(createWorkspace('ocr'), { id: 'failed', mode: 'ocr', status: 'failed', result: { error: 'Provider unavailable', logs: 'retry exhausted' } });
    expect(workspace.tab).toBe('report');
    expect(JSON.parse(exportText(workspace)).errors).toEqual(['Provider unavailable']);
    const html = renderToStaticMarkup(<WorkspaceOutput mode="ocr" workspace={workspace} busy={false} elapsed={0} onTab={noop} onText={noop} onTranslation={noop} copy={noop} download={noop} />);
    expect(html).toContain('Báo cáo lỗi');
    expect(html).toContain('Provider unavailable');
    expect(html).not.toContain('disabled=""');
  });
  it('renders and exports errors that happen before a job is created', () => {
    const workspace = { ...createWorkspace('translate'), tab: 'report' as const, errors: ['Upload rejected'] };
    expect(JSON.parse(exportText(workspace)).errors).toEqual(['Upload rejected']);
    const html = renderToStaticMarkup(<WorkspaceOutput mode="translate" workspace={workspace} busy={false} elapsed={0} onTab={noop} onText={noop} onTranslation={noop} copy={noop} download={noop} />);
    expect(html).toContain('Upload rejected');
  });
  it('translation has a source editor and translation result, without OCR controls or tabs', () => {
    expect(input('translate')).toContain('Văn bản gốc tiếng Ả Rập');
    expect(input('translate')).not.toContain('Tải lên tài liệu của bạn');
    expect(output('translate')).toContain('Bản dịch sẽ xuất hiện tại đây');
    expect(output('translate')).not.toContain('id="tab-text"');
    expect(defaultTab('translate')).toBe('translation');
  });
  it('OCR evaluation exposes the image and transcript as distinct inputs and opens the score report', () => {
    const markup = input('evaluate_ocr');
    expect(markup).toContain('Ảnh tài liệu gốc');
    expect(markup).toContain('Bản OCR cần đánh giá');
    expect(markup).toContain('Bản chuẩn để tính WER / CER');
    expect(defaultTab('evaluate_ocr')).toBe('report');
    expect(output('evaluate_ocr')).not.toContain('id="tab-text"');
    expect(output('evaluate_ocr')).toContain('id="tab-comparison"');
  });
  it('translation evaluation requests source and candidate translation, without file upload', () => {
    const markup = input('evaluate_translation');
    expect(markup).toContain('Văn bản gốc tiếng Ả Rập');
    expect(markup).toContain('Bản dịch cần đánh giá');
    expect(markup).not.toContain('type="file"');
    expect(output('evaluate_translation')).toContain('Kết quả đánh giá bản dịch sẽ xuất hiện tại đây');
    expect(output('evaluate_translation')).not.toContain('id="tab-translation"');
  });
  it.each(['translate', 'evaluate_ocr', 'evaluate_translation'] as const)('never renders an OCR result in %s', mode => {
    const stale: Job = { id: 'ocr-job', mode: 'ocr', status: 'completed', result: { outputs: [{ name: 'old.txt', text: 'OLD OCR RESULT', translation: '' }] } };
    expect(output(mode, stale)).not.toContain('OLD OCR RESULT');
  });
  it('keeps draft and result data separate for each mode', () => {
    const workspaces = createWorkspaces();
    workspaces.translate.source = 'Arabic translation draft';
    workspaces.ocr = withResult(workspaces.ocr, { id: '1', mode: 'ocr', status: 'completed', result: { outputs: [{ name: 'source.txt', text: 'OCR only', translation: '' }] } });
    expect(workspaces.ocr.output).toBe('OCR only');
    expect(workspaces.translate.source).toBe('Arabic translation draft');
    expect(workspaces.translate.output).toBe('');
    expect(workspaces.evaluate_ocr.job).toBeUndefined();
    expect(workspaces.evaluate_translation.candidate).toBe('');
  });
  it('restores the correct result tab for history and does not export fake empty reports', () => {
    expect(exportText(createWorkspace('evaluate_ocr'))).toBe('');
    const result = withResult(createWorkspace('translate'), { id: '2', mode: 'translate', status: 'completed', result: { outputs: [{ name: 'translation', text: 'source', translation: 'translated' }] } });
    expect(result.tab).toBe('translation');
    expect(exportText(result)).toBe('translated');
  });
});
