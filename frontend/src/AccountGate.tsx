import { useEffect, useState, type FormEvent } from 'react';
import App from './App';
import { api } from './api';
import { selectAccountStorage } from './localData';

export type Session = {
  csrf: string;
  expires_at: number;
  user: { id: string; email: string } | null;
  google_enabled: boolean;
};

const googleErrors: Record<string, string> = {
  google_unavailable: 'Đăng nhập Google chưa được cấu hình.',
  google_failed: 'Không thể xác nhận đăng nhập Google. Hãy thử lại.',
  storage_unavailable: 'Kho tài khoản tạm thời không truy cập được.',
};

export default function AccountGate() {
  const [session, setSession] = useState<Session>();
  const [register, setRegister] = useState(false);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(() => googleErrors[new URLSearchParams(location.search).get('login_error') ?? ''] || '');

  useEffect(() => {
    let cancelled = false;
    void api<Session>('/session').then(session => {
      if (cancelled) return;
      if (session.user) selectAccountStorage(session.user.id);
      setSession(session);
    }).catch(() => { if (!cancelled) setError('Không kết nối được máy chủ. Hãy tải lại trang.'); });
    return () => { cancelled = true; };
  }, []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || busy) return;
    setBusy(true);
    setError('');
    try {
      const current = await api<Session>('/session');
      if (current.user) { location.reload(); return; }
      await api<Session>(`/auth/password/${register ? 'register' : 'login'}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': current.csrf },
        body: JSON.stringify({ email, password }),
      });
      location.replace('/');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể đăng nhập.');
    } finally {
      setPassword('');
      setBusy(false);
    }
  }

  if (session?.user) return <App accountSession={session} />;

  return <main className="account-screen">
    <section className="account-card" aria-labelledby="account-title">
      <p className="account-brand">Arabic OCR Pipeline</p>
      <h1 id="account-title">{register ? 'Tạo tài khoản' : 'Đăng nhập'}</h1>
      <form className="account-form" onSubmit={submit}>
        <label htmlFor="account-email">Email</label>
        <input className="key-input" id="account-email" type="email" autoComplete="username" value={email}
          maxLength={254} onChange={event => setEmail(event.target.value)} required disabled={busy} />
        <label htmlFor="account-password">Mật khẩu</label>
        <input className="key-input" id="account-password" type="password" value={password}
          autoComplete={register ? 'new-password' : 'current-password'} minLength={register ? 12 : undefined}
          aria-describedby={register ? 'account-password-hint' : undefined}
          maxLength={72} onChange={event => setPassword(event.target.value)} required disabled={busy} />
        {register && <small id="account-password-hint">Ít nhất 12 ký tự, tối đa 72 byte UTF-8.</small>}
        {error && <p className="account-error" role="alert">{error}</p>}
        <button className="button primary" disabled={busy || !session}>
          {busy ? 'Đang xử lý…' : register ? 'Tạo tài khoản' : 'Đăng nhập'}
        </button>
      </form>
      {session?.google_enabled && <a className="button secondary" href="/api/auth/google/start">Đăng nhập bằng Google</a>}
      <button className="account-toggle" type="button" disabled={busy}
        onClick={() => { setRegister(!register); setPassword(''); setError(''); }}>
        {register ? 'Đã có tài khoản? Đăng nhập' : 'Chưa có tài khoản? Đăng ký'}
      </button>
    </section>
  </main>;
}
