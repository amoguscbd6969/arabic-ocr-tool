import { useUI } from './Locale';
import { useRef, type DragEvent } from 'react';
import { FileText, Plus, Upload, X } from 'lucide-react';
import type { Mode } from './config';
import { workspaceUI, type Workspace } from './workspace';

type Props = {
  mode: Mode; workspace: Workspace; preview: string; busy: boolean;
  sourceChanged: (value: string) => void; candidateChanged: (value: string) => void; referenceChanged: (value: string) => void;
  filesAdded: (files: FileList | File[]) => void; fileRemoved: (index: number) => void; fileSelected: (index: number) => void;
  importText: (file: File) => Promise<void>;
};
const images = '.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff';
const documents = images + ',.pdf,.doc,.docx,.ppt,.pptx,.ptt,.pttx,.xls,.xlsx,.csv,.tsv,.txt';
const size = (bytes: number) => bytes < 1024 * 1024 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;

function DocumentUpload({ mode, workspace, preview, busy, filesAdded, fileRemoved, fileSelected }: Props) {
  const t = useUI();
  const picker = useRef<HTMLInputElement>(null);
  const { files, selectedFile } = workspace;
  const oneImage = mode === 'evaluate_ocr';
  function dropped(event: DragEvent) { event.preventDefault(); if (!busy) filesAdded(event.dataTransfer.files); }
  return <div className={`upload-body ${oneImage ? 'image-evaluation-upload' : ''}`} onDragOver={event => event.preventDefault()} onDrop={dropped}>
    <input ref={picker} type="file" className="sr-only" aria-label={oneImage ? t("Tải ảnh gốc") : t("Tải tài liệu lên")} accept={oneImage ? images : documents} multiple={!oneImage} disabled={busy} onChange={event => { if (event.target.files) filesAdded(event.target.files); event.target.value = ''; }} />
    {!files.length ? <div className="dropzone"><div className="upload-icon"><Upload size={24} strokeWidth={1.5} /></div><h3>{oneImage ? t("Ảnh tài liệu gốc") : t("Tải lên tài liệu của bạn")}</h3><p>{oneImage ? t("Dùng ảnh để đối chiếu với bản OCR") : t("Kéo thả tệp vào đây hoặc chọn từ máy tính")}</p><button className="button secondary upload-button" disabled={busy} onClick={() => picker.current?.click()}><Plus size={15} />{oneImage ? t("Chọn ảnh gốc") : t("Chọn tài liệu")}</button><span className="upload-limit">{oneImage ? t("PNG, JPG, WEBP, TIFF · 1 ảnh") : t("PDF, ảnh, Word, Excel và nhiều định dạng khác")}<span>{t("Tối đa 25 MB")}</span></span></div>
      : <div className="file-workspace"><div className="file-preview">{preview ? <img src={preview} alt={`Xem trước ${files[selectedFile]?.name}`} /> : <div className="document-placeholder"><FileText size={35} strokeWidth={1.3} /><strong>{files[selectedFile]?.name}</strong><span>{size(files[selectedFile]?.size || 0)} {t("· Sẵn sàng xử lý")}</span></div>}{oneImage && <button className="icon-button remove-original" disabled={busy} aria-label={t("Xóa ảnh gốc")} onClick={() => fileRemoved(0)}><X size={14} /></button>}</div>{!oneImage && <div className="file-list">{files.map((file, index) => <div className={`file-item ${selectedFile === index ? 'selected' : ''}`} key={`${file.name}-${index}`}><button onClick={() => fileSelected(index)}><FileText size={15} /><span>{file.name}<small>{size(file.size)}</small></span></button><button className="icon-button" disabled={busy} aria-label={`Xóa ${file.name}`} onClick={() => fileRemoved(index)}><X size={13} /></button></div>)}<button className="add-file" disabled={busy} onClick={() => picker.current?.click()}><Plus size={15} />{t("Thêm tệp")}</button></div>}</div>}
  </div>;
}

function TextField({ id, label, value, onChange, disabled, placeholder }: { id: string; label: string; value: string; onChange: (value: string) => void; disabled: boolean; placeholder: string }) {
  const t = useUI();
  return <div className="workspace-text-field"><label htmlFor={id}>{t(label)}</label><textarea id={id} dir="auto" value={value} onChange={event => onChange(event.target.value)} disabled={disabled} placeholder={t(placeholder)} maxLength={100000} /><span className="field-counter">{value.length.toLocaleString()} {t("ký tự")}</span></div>;
}

export default function WorkspaceInput(props: Props) {
  const t = useUI();
  const { mode, workspace, busy, sourceChanged, candidateChanged, referenceChanged, importText } = props;
  const upload = mode === 'ocr' || mode === 'ocr_translate';
  return <>
    <div className="panel-header"><div className="panel-title">{upload ? <Upload size={16} /> : <FileText size={16} />}<h2>{t(workspaceUI[mode].inputTitle)}</h2></div><span className="muted small">{upload ? `${workspace.files.length} / 8 tệp` : mode === 'translate' ? t("AR · Tiếng Ả Rập") : t("Đầu vào đối chiếu")}</span></div>
    <div className={`input-scroll input-${mode}`}>
      {upload ? <DocumentUpload {...props} /> : mode === 'translate' ? <div className="translation-input"><TextField id="source" label={t("Văn bản gốc tiếng Ả Rập")} value={workspace.source} onChange={sourceChanged} disabled={busy} placeholder={t("Nhập hoặc dán văn bản tiếng Ả Rập cần dịch…")} /><label className="txt-upload"><Upload size={14} />{t("Nhập từ tệp TXT")}<input aria-label={t("Nhập văn bản từ tệp TXT")} type="file" accept=".txt" disabled={busy} onChange={event => { const file = event.target.files?.[0]; if (file) void importText(file); event.target.value = ''; }} /></label></div>
        : mode === 'evaluate_ocr' ? <div className="evaluation-grid ocr-evaluation-grid"><DocumentUpload {...props} /><div className="ocr-candidate-fields"><TextField id="candidate" label={t("Bản OCR cần đánh giá")} value={workspace.candidate} onChange={candidateChanged} disabled={busy} placeholder={t("Dán bản OCR để đối chiếu với ảnh gốc…")} /><details className="reference-disclosure"><summary>{t("Bản chuẩn để tính WER / CER")} <span>{t("· tùy chọn")}</span></summary><TextField id="reference" label={t("Bản chuẩn đã được kiểm tra")} value={workspace.reference} onChange={referenceChanged} disabled={busy} placeholder={t("Bản chép do con người kiểm tra…")} /></details></div></div>
          : <div className="evaluation-grid translation-evaluation-grid"><TextField id="source" label={t("Văn bản gốc tiếng Ả Rập")} value={workspace.source} onChange={sourceChanged} disabled={busy} placeholder={t("Nhập văn bản tiếng Ả Rập gốc…")} /><TextField id="candidate" label={t("Bản dịch cần đánh giá")} value={workspace.candidate} onChange={candidateChanged} disabled={busy} placeholder={t("Dán bản dịch cần kiểm tra…")} /></div>}
    </div>
  </>;
}
