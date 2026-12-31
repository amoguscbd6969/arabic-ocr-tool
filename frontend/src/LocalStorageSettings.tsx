import { useEffect, useRef, useState } from 'react';
import { exportLocalBackup, importLocalBackup } from './localData';
import { useUI } from './Locale';

export default function LocalStorageSettings() {
  const tr = useUI();
  const [storage, setStorage] = useState<StorageEstimate>();
  const [persistent, setPersistent] = useState(false);
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const picker = useRef<HTMLInputElement>(null);
  useEffect(() => {
    void navigator.storage?.estimate().then(setStorage);
    void navigator.storage?.persisted().then(setPersistent);
  }, []);
  const size = (value?: number) => value == null ? '—' : `${(value / 1024 / 1024).toFixed(1)} MB`;
  async function backup() {
    setBusy(true); setMessage('');
    try {
      const url = URL.createObjectURL(await exportLocalBackup(password));
      const link = document.createElement('a');
      link.href = url;
      link.download = `arabic-ocr-backup-${new Date().toISOString().slice(0, 10)}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setPassword('');
      setMessage(tr('Đã xuất bản sao lưu mã hóa, gồm file gốc, lịch sử, cài đặt và key.'));
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }
  async function restore(file: File) {
    setBusy(true); setMessage('');
    try {
      await importLocalBackup(file, password);
      setPassword('');
      window.location.reload();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }
  return <section className="preference-section preference-wide">
    <h3>{tr('Dữ liệu trên thiết bị này')}</h3>
    <div className="preference-subgrid">
      <div className="preference-subpanel">
        <h4>{tr('Bộ nhớ cục bộ')}</h4>
        <p>{tr('Key, cài đặt và lịch sử chỉ nằm trong IndexedDB của trình duyệt. Lịch sử không bị giới hạn số tác vụ; dung lượng phụ thuộc trình duyệt và thiết bị. Xóa dữ liệu trang hoặc dùng cửa sổ riêng tư có thể làm mất dữ liệu.')}</p>
        <dl className="account-metrics">
          <dt>{tr('Đã dùng trên thiết bị')}</dt><dd>{size(storage?.usage)}</dd>
          <dt>{tr('Dung lượng trình duyệt cho phép')}</dt><dd>{size(storage?.quota)}</dd>
          <dt>{tr('Lưu trữ bền vững')}</dt><dd>{persistent ? tr('Đã được trình duyệt cấp') : tr('Chưa được cấp')}</dd>
        </dl>
        <button type="button" className="button secondary" onClick={async () => { setPersistent(await navigator.storage.persist()); }}>
          {tr('Yêu cầu giữ dữ liệu trên thiết bị')}
        </button>
      </div>
      <div className="preference-subpanel">
        <h4>{tr('Sao lưu & khôi phục mã hóa')}</h4>
        <p>{tr('Bản sao lưu chứa cả key và được mã hóa bằng mật khẩu bạn đặt. Giữ mật khẩu để khôi phục trên trình duyệt hoặc thiết bị khác.')}</p>
        <label>
          {tr('Mật khẩu bản sao lưu')}
          <input className="key-input preference-input" type="password" value={password} autoComplete="new-password" minLength={12} maxLength={256} onChange={event => setPassword(event.target.value)} placeholder={tr('Ít nhất 12 ký tự')} />
        </label>
        <div className="key-manager-actions">
          <button type="button" className="button secondary" disabled={busy || password.length < 12} onClick={() => void backup()}>{tr('Xuất sao lưu mã hóa')}</button>
          <button type="button" className="button secondary" disabled={busy || password.length < 12} onClick={() => picker.current?.click()}>{tr('Nhập sao lưu')}</button>
          <input ref={picker} type="file" accept=".json" className="sr-only" aria-label={tr('Nhập sao lưu local')} disabled={busy} onChange={event => { const file = event.target.files?.[0]; if (file) void restore(file); event.target.value = ''; }} />
        </div>
        {message && <p role="status">{message}</p>}
      </div>
    </div>
  </section>;
}
