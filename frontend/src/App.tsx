import { useEffect, useRef, useState } from 'react';
import { ArrowLeftRight, ArrowRight, Check, ChevronDown, ChevronRight, CircleHelp, ClipboardCheck, FileCheck2, FileText, KeyRound, Languages, LoaderCircle, LockKeyhole, Menu, Plus, ScanLine, Settings2, ShieldCheck, Sparkles, Trash2, X } from 'lucide-react';
import { api, ApiError } from './api';
import type { Session as AccountSession } from './AccountGate';
import { providers, type Provider } from './providers';
import { localKeys, addLocalKey, manageLocalKey, localHistory, readLocalJob, saveLocalJob, deleteLocalJob, localPreferences, saveLocalPreferences, serveProviderRequest } from './localData';
import { LanguageContext, localized } from './Locale';
import PersonalSettings, { defaultPreferences, personalizedConfig, uiText, type Preferences } from './PersonalSettings';
import WorkspaceInput from './WorkspaceInput';
import SplitPane from './SplitPane';
import ModelSelect from './ModelSelect';
import { ModelSearchToggle, planOptions, useModelSearch } from './ModelSearch';
import PreprocessPicker, { defaultMethod, storedMethod, type PreprocessMethod } from './PreprocessPicker';
import WorkspaceOutput from './WorkspaceOutput';
import useWorkspaces from './useWorkspaces';
import { createWorkspace, defaultTab, exportText, withResult, type Job, type Workspace } from './workspace';
import { defaults, detectPlan, planInfo, plans, roles, type Config, type Mode, type Models, type Plan } from './config';

type SavedKey = { id: string; name: string; provider?: Provider; suffix: string; created: number; active: boolean; paused: boolean };
type KeyList = { keys: SavedKey[]; has_key: boolean };
type Session = AccountSession & { has_key: boolean };
const modes = [
  { id: 'ocr', label: 'Nhận dạng OCR', icon: ScanLine, title: 'Đọc tài liệu. Giữ trọn ý nghĩa.', description: 'Biến hình ảnh và tài liệu tiếng Ả Rập thành văn bản, qua nhiều lượt đối chiếu độc lập.' },
  { id: 'ocr_translate', label: 'OCR + Dịch', icon: Languages, title: 'Từ tài liệu đến bản dịch.', description: 'Nhận dạng tiếng Ả Rập, kiểm tra chéo và dịch sang ngôn ngữ bạn chọn.' },
  { id: 'translate', label: 'Dịch văn bản', icon: ArrowLeftRight, title: 'Đưa ngôn ngữ đến gần hơn.', description: 'Dịch văn bản tiếng Ả Rập với mô hình cục bộ và lựa chọn kiểm chứng độc lập.' },
  { id: 'evaluate_ocr', label: 'Đánh giá OCR', icon: FileCheck2, title: 'Thêm một góc nhìn độc lập.', description: 'Đối chiếu bản OCR với ảnh gốc. Thêm bản chuẩn để tính WER và CER chính xác.' },
  { id: 'evaluate_translation', label: 'Đánh giá bản dịch', icon: ClipboardCheck, title: 'Kiểm chứng từng ý nghĩa.', description: 'Đánh giá độ đầy đủ và trung thành của bản dịch so với văn bản tiếng Ả Rập gốc.' },
] as const;
const languages = [['vi', 'Tiếng Việt'], ['en', 'English'], ['fr', 'Français'], ['de', 'Deutsch'], ['es', 'Español'], ['it', 'Italiano'], ['pt', 'Português'], ['ru', 'Русский'], ['zh', '中文'], ['ja', '日本語'], ['ko', '한국어'], ['tr', 'Türkçe'], ['id', 'Bahasa Indonesia']];
const supported = '.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.pdf,.doc,.docx,.ppt,.pptx,.ptt,.pttx,.xls,.xlsx,.csv,.tsv,.txt';

export default function App({ accountSession }: { accountSession: AccountSession }) {
  const [config, setConfig] = useState<Config>();
  const rawConfig = useRef<Config | undefined>(undefined);
  const [preferences, setPreferences] = useState<Preferences>(defaultPreferences);
  const [personalPage, setPersonalPage] = useState(false);
  const [savingPreferences, setSavingPreferences] = useState(false);
  const tr = (text: string) => localized(preferences.language, text);
  const t = (key: string) => uiText(preferences.language, key);
  const [session, setSession] = useState<Session>({ ...accountSession, has_key: false });
  const [loggingOut, setLoggingOut] = useState(false);
  const [mode, setMode] = useState<Mode>('ocr');
  const { workspace, field, replace } = useWorkspaces(mode);
  const [files, setFiles] = field('files');
  const [selectedFile, setSelectedFile] = field('selectedFile');
  const [source, setSource] = field('source');
  const [candidate, setCandidate] = field('candidate');
  const [reference, setReference] = field('reference');
  const [job, setJob] = field('job');
  const [, setTab] = field('tab');
  const [, setOutput] = field('output');
  const [, setTranslation] = field('translation');
  const snapshots = useRef<Record<string, Workspace>>({});
  const [basePlan, setBasePlan] = useState<Plan>('lite');
  const [models, setModels] = useState<Models>({});
  const [preview, setPreview] = useState('');
  const [target, setTarget] = useState('vi');
  const [documentMode, setDocumentMode] = useState('mixed');
  const [preprocessMethod, setPreprocessMethod] = useState<PreprocessMethod>(defaultMethod);
  const [translationMode, setTranslationMode] = useState('verified');
  const [inferUnclear, setInferUnclear] = useState(true);
  const [evolution, setEvolution] = useState(true);
  const [advanced, setAdvanced] = useState(false);
  const [settingsTab, setSettingsTab] = useState<'settings' | 'history'>('settings');
  const [keyPage, setKeyPage] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [key, setKey] = useState('');
  const [keyName, setKeyName] = useState('');
  const [keyProvider, setKeyProvider] = useState<Provider>('openrouter');
  const [savedKeys, setSavedKeys] = useState<SavedKey[]>([]);
  const [addingKey, setAddingKey] = useState(false);
  const [keyBusy, setKeyBusy] = useState(false);
  const [history, setHistory] = useState<Job[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [started, setStarted] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const keyRef = useRef<HTMLInputElement>(null);
  const busy = submitting || !!job && ['queued', 'running'].includes(job.status);
  const activeMode = modes.find(item => item.id === mode)!;
  const plan = config ? detectPlan(config, models) : 'lite';
  const isTranslation = ['ocr_translate', 'translate', 'evaluate_translation'].includes(mode);
  const hasUpload = ['ocr', 'ocr_translate', 'evaluate_ocr'].includes(mode);
  const search = useModelSearch();
  const catalog = rawConfig.current;
  const ocrOptions = catalog ? planOptions(catalog, basePlan, preferences.free_fallback_models, search.all, search.remote) : [];
  const judgeOptions = catalog ? planOptions(catalog, preferences.translation_profile, preferences.free_fallback_models, search.all, search.remote, true) : [];
  const isEvaluation = mode.startsWith('evaluate');
  const usesOcrPlan = mode === 'ocr' || mode === 'ocr_translate' || mode === 'evaluate_ocr';
  const showOcrModels = mode === 'ocr' || mode === 'ocr_translate';
  const showEvalOcrModels = mode === 'evaluate_ocr';
  const showJudgeModel = mode === 'evaluate_translation' || (mode === 'translate' || mode === 'ocr_translate') && translationMode === 'verified';
  const showAnyModel = showOcrModels || showEvalOcrModels || showJudgeModel;

  useEffect(() => {
    let alive = true;
    Promise.all([api<Config>('/config'), localPreferences()]).then(([settings, savedPreferences]) => {
      if (alive) { rawConfig.current = settings; applyPreferences(savedPreferences, settings); void localKeys().then(updateKeys).catch(err => showError(message(err))); void localHistory().then(items => { if (alive) { setHistory(items); const active = items.find(item => ['queued', 'running'].includes(item.status)); if (active) void openHistory(active); } }).catch(err => showError(message(err))); void navigator.storage?.persist?.(); }
    }).catch(() => { if (alive) showError(tr("Không kết nối được API qua /api. Kiểm tra backend hoặc cấu hình proxy Vite rồi tải lại trang.")); });
    return () => { alive = false; };
  }, []);
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { document.documentElement.dataset.theme = preferences.theme === 'system' ? (media.matches ? 'dark' : 'light') : preferences.theme; };
    document.documentElement.lang = preferences.language;
    document.documentElement.dir = preferences.language === 'ar' ? 'rtl' : 'ltr';
    apply(); media.addEventListener('change', apply);
    return () => media.removeEventListener('change', apply);
  }, [preferences.theme, preferences.language]);
  useEffect(() => {
    const file = files[selectedFile];
    if (!file?.type.startsWith('image/')) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [files, selectedFile]);
  useEffect(() => {
    if (!keyPage) return;
    setKey(''); setKeyName(''); setAddingKey(false);
    void localKeys().then(updateKeys).catch(err => showError(message(err)));
  }, [keyPage]);
  useEffect(() => { if (keyPage && addingKey) keyRef.current?.focus(); }, [keyPage, addingKey]);
  useEffect(() => {
    if (!helpOpen) return;
    const previous = document.activeElement as HTMLElement | null;
    const originalOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (helpOpen) (document.querySelector('.modal button') as HTMLElement | null)?.focus();
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !keyBusy) { setHelpOpen(false); }
      if (event.key === 'Tab') {
        const focusable = Array.from(document.querySelectorAll<HTMLElement>('.modal button:not(:disabled), .modal input:not(:disabled), .modal a[href]'));
        const first = focusable[0], last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    };
    window.addEventListener('keydown', dismiss);
    return () => { window.removeEventListener('keydown', dismiss); document.body.style.overflow = originalOverflow; previous?.focus(); };
  }, [helpOpen, keyBusy]);
  useEffect(() => { if (!toast) return; const timer = setTimeout(() => setToast(''), 3500); return () => clearTimeout(timer); }, [toast]);
  useEffect(() => {
    if (!busy || !started) return;
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [busy, started]);
  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const remote = await api<Job>(`/jobs/${job.id}`);
        const saved = await readLocalJob(job.id);
        const updated = { ...saved, ...remote };
        if (stopped) return;
        if (['completed', 'failed', 'cancelled'].includes(updated.status)) {
          await saveLocalJob(updated);
          void api(`/jobs/${job.id}/history`, { method: 'DELETE', headers: { 'X-CSRF-Token': session?.csrf ?? '' } }).catch(() => {});
        }
        setJob(updated);
        if (['completed', 'failed', 'cancelled'].includes(updated.status)) {
          if (updated.status === 'completed') {
            displayResult(updated);
            setToast(tr("Đã xử lý xong tài liệu."));
          }
          if (updated.status === 'failed') showError(updated.result?.error || tr("Pipeline gặp lỗi."));
          setHistory(items => [updated, ...items.filter(item => item.id !== updated.id)]);
          return;
        }
      } catch (err) {
        if (err instanceof ApiError && [401, 404].includes(err.status)) {
          if (err.status === 401) { location.reload(); return; }
          const saved = await readLocalJob(job.id);
          if (saved) {
            const failed = { ...saved, status: 'failed', result: { error: 'Server đã khởi động lại hoặc hết phiên. Input vẫn nằm local để chạy lại.' } };
            await saveLocalJob(failed); setJob(failed); setHistory(await localHistory());
          }
          return;
        }
        if (!stopped) showError(message(err));
      }
      if (!stopped) timer = setTimeout(poll, 1800);
    };
    timer = setTimeout(poll, 500);
    return () => { stopped = true; clearTimeout(timer); };
  }, [job?.id, job?.status]);

  useEffect(() => {
    if (!job || !session || !['queued', 'running'].includes(job.status)) return;
    const controller = new AbortController(); let timer: ReturnType<typeof setTimeout>;
    const pump = async () => {
      try {
        const pending = await api<{ id: string; body: Record<string, unknown> } | null>(`/jobs/${job.id}/provider`);
        if (pending) {
          const saved = await readLocalJob(job.id);
          const options = saved?.input?.options;
          const allowed = [...Object.values((options?.models ?? {}) as Models), ...((options?.free_fallback_models ?? []) as string[]), String(options?.translation_model ?? '')];
          const send = async () => {
            const current = await api<{ id: string } | null>(`/jobs/${job.id}/provider`);
            if (current?.id === pending.id) await serveProviderRequest(job.id, pending, allowed, session.csrf, controller.signal);
          };
          if (navigator.locks) await navigator.locks.request(`ocr-provider-${job.id}-${pending.id}`, { ifAvailable: true }, async lock => { if (lock) await send(); });
          else await send();
        }
      } catch (err) { if (!controller.signal.aborted) showError(message(err)); }
      if (!controller.signal.aborted) timer = setTimeout(pump, 700);
    };
    void pump();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [job?.id, !!job && ['queued', 'running'].includes(job.status), session?.csrf]);
  useEffect(() => {
    if (!job || job.status !== 'completed') return;
    const timer = setTimeout(async () => {
      try {
        const saved = await readLocalJob(job.id);
        if (saved) await saveLocalJob({ ...saved, editedOutput: workspace.output, editedTranslation: workspace.translation });
      } catch (err) { showError(message(err)); }
    }, 600);
    return () => clearTimeout(timer);
  }, [job?.id, job?.status, workspace.output, workspace.translation]);
  function applyPreferences(value: Preferences, source: Config) {
    const updated = personalizedConfig(source, value);
    setPreferences(value); setConfig(updated); setBasePlan(value.default_plan);
    setModels({ ...defaults(updated, value.default_plan), translation_judge: value.plan_models[value.default_plan]?.translation_judge ?? updated.translation_judges[value.translation_profile] });
    setTranslationMode(value.translation_mode); setTarget(value.target);
    setInferUnclear(value.infer_unclear); setEvolution(value.evolution);
  }
  async function savePreferences(value: Preferences) {
    setSavingPreferences(true); showError('');
    try {
      const saved = await saveLocalPreferences(value);
      if (rawConfig.current) applyPreferences(saved, rawConfig.current);
      setToast(value.language === 'en' ? 'Settings saved.' : value.language === 'ar' ? tr("تم حفظ الإعدادات.") : tr("Đã lưu cài đặt cá nhân."));
    } catch (err) { showError(message(err)); } finally { setSavingPreferences(false); }
  }
  function showError(text: string) {
    setError(text);
    if (text) replace(mode, current => ({ ...current, tab: 'report', errors: [...(current.errors ?? []), text].filter((value, index, items) => items.indexOf(value) === index) }));
  }
  function message(err: unknown) { return err instanceof Error ? err.message : tr("Có lỗi xảy ra. Hãy thử lại."); }
  function displayResult(result: Job) {
    const targetMode = result.mode ?? mode;
    replace(targetMode, current => withResult(current, { ...result, mode: targetMode }));
  }
  async function openHistory(result: Job) {
    if (busy) return;
    try {
      result = await readLocalJob(result.id) ?? result;
      const targetMode = result.mode ?? 'ocr';
      const saved = snapshots.current[result.id] ?? createWorkspace(targetMode);
      const options = result.input?.options;
      const restoredFiles = result.localFiles ?? [];
      const restored = { ...saved, files: restoredFiles.length ? restoredFiles : saved.files,
        source: options?.source_text ?? saved.source, candidate: options?.candidate_text ?? saved.candidate,
        reference: options?.reference_text ?? saved.reference };
      if (options) {
        if (typeof options.infer_unclear === 'boolean') setInferUnclear(options.infer_unclear);
        if (options.models) setModels(options.models as Models);
        const previousPlan = plans.find(p => p === options.profile);
        if (previousPlan) setBasePlan(previousPlan);
        if (typeof options.target === 'string') setTarget(options.target);
        if (typeof options.translation_mode === 'string') setTranslationMode(options.translation_mode);
        if (typeof options.document_mode === 'string') setDocumentMode(options.document_mode);
        if (result.mode === 'ocr' || result.mode === 'ocr_translate') setPreprocessMethod(storedMethod(options.preprocess_method));
        if (typeof options.evolution === 'boolean') setEvolution(options.evolution);
      }
      replace(targetMode, withResult(restored, { ...result, mode: targetMode }));
      setKeyPage(false); setPersonalPage(false); setKey(''); setMode(targetMode); showError(''); setSidebarOpen(false);
    } catch (err) { showError(message(err)); }
  }
  async function deleteHistory(id: string) {
    try {
      await deleteLocalJob(id);
      setHistory(items => items.filter(item => item.id !== id));
      delete snapshots.current[id];
      if (job?.id === id) replace(mode, createWorkspace(mode));
      setToast(tr("Đã xóa tác vụ và toàn bộ input/output đã lưu."));
    } catch (err) { showError(message(err)); }
  }
  function selectPlan(next: Plan) {
    if (!config) return;
    setBasePlan(next); setModels({ ...defaults(config, next), translation_judge: preferences.plan_models[next]?.translation_judge ?? config.translation_judges[preferences.translation_profile] });
  }
  function switchMode(next: Mode) {
    if (busy) return;
    setKeyPage(false); setPersonalPage(false); setKey(''); setMode(next); showError(''); setToast(''); setSidebarOpen(false); setSettingsTab('settings');
  }
  function addFiles(incoming: FileList | File[]) {
    const next = [...files, ...Array.from(incoming)];
    if (next.length > (mode === 'evaluate_ocr' ? 1 : 8)) { showError(mode === 'evaluate_ocr' ? tr("Đánh giá OCR nhận đúng một ảnh gốc.") : tr("Tối đa 8 tệp mỗi lần chạy.")); return; }
    if (next.reduce((sum, file) => sum + file.size, 0) > 25 * 1024 * 1024) { showError(tr("Tổng dung lượng tối đa là 25 MB.")); return; }
    const allowed = (mode === 'translate' ? '.txt' : mode === 'evaluate_ocr' ? '.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff' : supported).split(',');
    if (next.some(file => !allowed.includes(`.${file.name.split('.').pop()?.toLowerCase()}`))) { showError(tr("Định dạng tệp không hỗ trợ.")); return; }
    setFiles(next); setSelectedFile(0); showError('');
  }
  async function importSource(file: File) {
    if (file.size > 25 * 1024 * 1024 || !file.name.toLowerCase().endsWith('.txt')) { showError(tr("Hãy chọn tệp TXT UTF-8 tối đa 25 MB.")); return; }
    try {
      const value = await file.text();
      if (value.length > 100000) { showError(tr("Văn bản tối đa 100.000 ký tự.")); return; }
      setSource(value.replace(/^\uFEFF/, '')); setFiles([]); showError('');
      setToast(tr("Đã nhập TXT. Bạn có thể sửa văn bản trước khi dịch."));
    } catch { showError(tr("Không đọc được tệp TXT.")); }
  }
  function updateKeys(result: KeyList) {
    setSavedKeys(result.keys);
    setSession(current => current && { ...current, has_key: result.has_key });
  }
  async function saveKey() {
    setKeyBusy(true); showError('');
    try {
      updateKeys(await addLocalKey(keyName, key.trim(), keyProvider));
      setKey(''); setKeyName(''); setAddingKey(false);
      setToast(tr("Đã chia sẻ key cho OCR và chọn làm key đang dùng."));
    } catch (err) { showError(message(err)); } finally { setKeyBusy(false); }
  }
  async function manageKey(id: string, action: 'active' | 'remove' | 'pause' | 'resume') {
    setKeyBusy(true); showError('');
    try {
      updateKeys(await manageLocalKey(id, action));
      setToast(action === 'active' ? tr("Đã đổi key dùng cho tác vụ tiếp theo.") : action === 'pause' ? tr("Đã tạm dừng key cho tác vụ mới.") : action === 'resume' ? tr("Key đã sẵn sàng. Chọn Sử dụng để dùng key này.") : tr("Đã gỡ key khỏi ứng dụng OCR."));
    } catch (err) { showError(message(err)); } finally { setKeyBusy(false); }
  }
  async function run() {
    if (!config || !session) return;
    if (hasUpload && !files.length) { showError(tr("Hãy tải ảnh hoặc tài liệu lên trước khi chạy.")); return; }
    if (mode === 'translate' && !files.length && !source.trim()) { showError(tr("Hãy nhập văn bản cần dịch.")); return; }
    if (mode === 'evaluate_translation' && !source.trim()) { showError(tr("Hãy nhập văn bản gốc tiếng Ả Rập.")); return; }
    if (isEvaluation && !candidate.trim()) { showError(tr("Hãy nhập bản cần đánh giá.")); return; }
    const localOnly = mode === 'translate' && translationMode === 'fast' || mode === 'ocr' && documentMode === 'mixed' && files.length > 0 && files.every(file => file.name.toLowerCase().endsWith('.txt'));
    if (!session.has_key && !localOnly) { showError(tr("Thêm API key của provider trước khi chạy pipeline.")); setPersonalPage(false); setKeyPage(true); return; }
    replace(mode, current => ({ ...current, errors: [] }));
    setSubmitting(true); showError(''); setElapsed(0); setStarted(Date.now());
    try {
      const form = new FormData();
      const runOptions = { mode, profile: plan, models, target, translation_profile: preferences.translation_profile, free_fallback_models: preferences.free_fallback_models, translation_model: preferences.translation_model, translation_mode: translationMode, document_mode: documentMode, infer_unclear: inferUnclear, evolution, source_text: source, candidate_text: candidate, reference_text: reference,
        ...(mode === 'ocr' || mode === 'ocr_translate' ? { preprocess_method: preprocessMethod } : {}),
      };
      form.append('options', JSON.stringify(runOptions));
      files.forEach(file => form.append('files', file));
      const created = await api<Job>('/jobs', { method: 'POST', headers: { 'X-CSRF-Token': session.csrf }, body: form });
      const local: Job = { ...created, mode, created: Date.now() / 1000, localFiles: [...files], input: { options: runOptions, files: Object.fromEntries(files.map((file, index) => [`document_${index + 1}.${file.name.split('.').pop()}`, file.name])) } };
      try { await saveLocalJob(local); } catch (err) {
        await api(`/jobs/${created.id}`, { method: 'DELETE', headers: { 'X-CSRF-Token': session.csrf } });
        throw err;
      }
      setHistory(items => [local, ...items.filter(item => item.id !== local.id)]);
      snapshots.current[created.id] = { ...workspace };
      setOutput(''); setTranslation(''); setJob(local); setTab(defaultTab(mode));
    } catch (err) { showError(message(err)); } finally { setSubmitting(false); }
  }
  async function cancel() {
    if (!job) return;
    try {
      const result = await api<{ status: string }>(`/jobs/${job.id}`, { method: 'DELETE', headers: { 'X-CSRF-Token': session?.csrf ?? '' } });
      const saved = await readLocalJob(job.id);
      if (saved) await saveLocalJob({ ...saved, status: result.status });
      setHistory(await localHistory());
      setJob(current => current && { ...current, status: result.status }); setToast(tr("Đã gửi yêu cầu dừng tác vụ."));
    } catch (err) { showError(message(err)); }
  }
  const visibleText = exportText(workspace);
  function download() {
    const url = URL.createObjectURL(new Blob([visibleText], { type: workspace.tab === 'report' || workspace.tab === 'json' ? 'application/json;charset=utf-8' : 'text/plain;charset=utf-8' }));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = `arabic-ocr-${workspace.tab}.${workspace.tab === 'report' || workspace.tab === 'json' ? 'json' : 'txt'}`; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function copy() { try { await navigator.clipboard.writeText(visibleText); setToast(tr("Đã sao chép kết quả.")); } catch { showError(tr("Trình duyệt chặn clipboard. Bạn có thể chọn và sao chép văn bản.")); } }
  function reset() { if (busy) return; replace(mode, createWorkspace(mode)); setElapsed(0); setStarted(0); showError(''); }
  function sample() {
    setFiles([new File([tr("مرحباً بكم في أداة قراءة الوثائق العربية\n\nنحوّل الوثائق العربية إلى نصوص واضحة وقابلة للتحرير.\nنحافظ على ترتيب الفقرات والأسماء والأرقام كما وردت في المصدر.\n\nهذا نص تجريبي للتأكد من اتصال واجهة المستخدم بخط المعالجة.")], 'arabic-ocr-example.txt', { type: 'text/plain' })]);
    setSelectedFile(0); showError(''); setToast(tr("Đã thêm TXT mẫu. Nhấn chạy để thử luồng trích xuất, không cần API key."));
  }

  async function signOut() {
    setLoggingOut(true);
    try {
      await api('/auth/logout', { method: 'POST', headers: { 'X-CSRF-Token': session.csrf } });
      location.replace('/');
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) location.reload();
      else showError(message(err));
    } finally {
      setLoggingOut(false);
    }
  }

  return <LanguageContext.Provider value={preferences.language}><div className={`app-shell ${personalPage || keyPage ? 'personal-settings-shell' : ''}`}>
    {sidebarOpen && <button className="mobile-scrim" aria-label={tr("Đóng menu")} onClick={() => setSidebarOpen(false)} />}
    <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
      <a className="brand" href="/" aria-label="Arabic OCR Pipeline">
        <ScanLine size={27} strokeWidth={2.2} />
        <span>Arabic OCR<span>Pipeline</span></span>
      </a>
      <div className="workspace-switch"><span className="workspace-avatar">A</span><span>{tr("Workspace cá nhân")}<small>Arabic OCR Pipeline</small></span><ChevronDown size={14} /></div>
      <div className="nav-caption">{t('tools')}</div>
      <nav aria-label={tr("Chế độ xử lý")}>
        {modes.map(item => <button key={item.id} className={`nav-item ${!keyPage && !personalPage && mode === item.id ? 'active' : ''}`} disabled={busy} onClick={() => switchMode(item.id)} aria-current={!keyPage && !personalPage && mode === item.id ? 'page' : undefined}><item.icon size={18} strokeWidth={1.7} /><span>{t(item.id)}</span></button>)}
      </nav>
      <div className="sidebar-rule" />
      <button className={`nav-item key-nav ${keyPage ? 'active' : ''} ${session?.has_key ? 'connected' : ''}`} aria-current={keyPage ? 'page' : undefined} onClick={() => { showError(''); setPersonalPage(false); setKeyPage(true); setSidebarOpen(false); }} disabled={!session || busy}><KeyRound size={18} strokeWidth={1.7} /><span>{t('keys')}</span><span className={`status-dot ${session?.has_key ? 'green' : ''}`} /></button>
      <button className={`nav-item ${personalPage ? 'active' : ''}`} aria-current={personalPage ? 'page' : undefined} disabled={!session || busy} onClick={() => { setPersonalPage(true); setKeyPage(false); setKey(''); setSidebarOpen(false); showError(''); }}><Settings2 size={18} /><span>{t('settings')}</span></button>
      <div className="sidebar-bottom">
        <button className="help-link" onClick={() => setHelpOpen(true)}><CircleHelp size={17} />{t('help')}<ArrowRight size={14} /></button>
        <div className="user-profile account-profile">
          <span className="profile-avatar" aria-hidden="true">{session.user?.email[0].toUpperCase()}</span>
          <span className="account-profile-name" title={session.user?.email}>{session.user?.email}</span>
          <button className="text-button" disabled={loggingOut} onClick={() => void signOut()}>{tr("Đăng xuất")}</button>
        </div>
      </div>
    </aside>

    <div className="main-shell">
      <header className="topbar">
        <div className="page-title"><button className="icon-button mobile-menu" aria-label={tr("Mở menu")} onClick={() => setSidebarOpen(true)}><Menu size={20} /></button><>{personalPage ? <Settings2 size={20} /> : keyPage ? <KeyRound size={20} strokeWidth={1.7} /> : <activeMode.icon size={20} strokeWidth={1.7} />}</><h1>{personalPage ? t('settings') : keyPage ? t('keys') : t(mode)}</h1><button className="icon-button title-help" aria-label={tr("Tìm hiểu chế độ xử lý")} onClick={() => setHelpOpen(true)}><CircleHelp size={15} /></button></div>
        <div className="topbar-right"><span className="local-badge"><span className={`status-dot ${session ? 'green' : ''}`} />{session ? tr("Chạy cục bộ") : tr("Đang kết nối")}</span>{!keyPage && !personalPage && <button className="button secondary" onClick={reset} disabled={busy}><Plus size={15} />{tr("Phiên mới")}</button>}</div>
      </header>
      {error && !keyPage && <div className="notice error" role="alert"><span>{error}</span><button className="icon-button" aria-label={tr("Đóng thông báo")} onClick={() => showError('')}><X size={15} /></button></div>}
      <main>{personalPage && rawConfig.current ? <PersonalSettings config={rawConfig.current} preferences={preferences} saving={savingPreferences} onSave={savePreferences} /> : keyPage ? <section className="key-management-page"><div className="key-management-card">

      <h2>{tr("Key trên thiết bị này")}</h2>
      <p>{tr("Key chỉ lưu trên thiết bị này và được gửi trực tiếp tới provider tương ứng. Mỗi provider có một key đang dùng riêng.")}</p>
      <div className="key-manager-actions"><div className="key-provider-field"><label className="field-label" htmlFor="key-provider">{tr("Nhà cung cấp")}</label><select id="key-provider" className="key-provider-select" value={keyProvider} disabled={keyBusy} onChange={event => { setKeyProvider(event.target.value as Provider); setKey(''); }}>{Object.entries(providers).map(([id, provider]) => <option key={id} value={id}>{provider.name}</option>)}</select></div><a className="button primary" href={providers[keyProvider].keysUrl} target="_blank" rel="noreferrer">{tr("Tạo key tại provider")}<ArrowRight size={14} /></a><button className="button secondary" disabled={keyBusy} onClick={() => setAddingKey(true)}><Plus size={14} />{tr("Thêm key trên thiết bị")}</button></div>
      <p className="small muted">{tr("Chọn provider rồi dán key có sẵn. Model dùng key của provider tương ứng nếu đang hoạt động; nếu chưa có thì dùng OpenRouter. Các model :free và Free models · Auto vẫn dùng OpenRouter.")}</p>
      <p className="small muted">{tr("Google API dùng quota và bảng giá của project Google. Nhập key không tự chuyển plan thành miễn phí. Chi phí ước tính hiện dựa trên giá OpenRouter; số dư chỉ hỗ trợ OpenRouter.")}</p>
      <div className="keys-table-wrap"><table className="keys-table"><caption className="sr-only">{tr("Các API key đã lưu")}</caption><thead><tr><th scope="col">{tr("Tên key")}</th><th scope="col">{tr("Nhà cung cấp")}</th><th scope="col">Key</th><th scope="col">{tr("Ngày thêm")}</th><th scope="col">{tr("Trạng thái")}</th><th scope="col">{tr("Thao tác")}</th></tr></thead><tbody>{savedKeys.map(item => <tr key={item.id}><td><strong>{item.name}</strong></td><td>{providers[item.provider ?? 'openrouter'].name}</td><td><code>••••{item.suffix}</code></td><td>{new Date(item.created * 1000).toLocaleDateString('vi-VN')}</td><td><span className={`key-state ${item.paused ? 'paused' : item.active ? 'selected' : 'ready'}`}>{item.paused ? tr("Tạm dừng") : item.active ? tr("Đang dùng") : tr("Sẵn sàng")}</span></td><td><div className="key-row-actions">{!item.active && !item.paused && <button className="text-button" disabled={keyBusy} onClick={() => void manageKey(item.id, 'active')}>{tr("Sử dụng")}</button>}<button className="text-button" disabled={keyBusy} onClick={() => void manageKey(item.id, item.paused ? 'resume' : 'pause')}>{item.paused ? tr("Tiếp tục") : tr("Tạm dừng")}</button><button className="icon-button danger" title={tr("Gỡ key khỏi OCR")} aria-label={`Gỡ key ${item.name}`} disabled={keyBusy} onClick={() => void manageKey(item.id, 'remove')}><Trash2 size={16} /></button></div></td></tr>)}</tbody></table>{!savedKeys.length && <div className="keys-empty"><KeyRound size={28} /><h3>{tr("Chưa có key local")}</h3><p>{tr("Thêm API key của provider để sử dụng cho tác vụ.")}</p></div>}</div>
      {addingKey && <div className="share-key-form"><label className="field-label" htmlFor="key-name">{tr("Tên gợi nhớ")}</label><input id="key-name" className="key-input" value={keyName} onChange={event => setKeyName(event.target.value)} placeholder={tr("Ví dụ: OCR cá nhân")} maxLength={80} disabled={keyBusy} /><label className="field-label spaced" htmlFor="api-key">{tr("Key muốn lưu local")} · {providers[keyProvider].name}</label><input ref={keyRef} id="api-key" className="key-input" type="password" value={key} onChange={event => setKey(event.target.value)} placeholder={providers[keyProvider].placeholder} autoComplete="off" spellCheck={false} maxLength={512} disabled={keyBusy} /><div className="modal-actions"><button className="text-button" disabled={keyBusy} onClick={() => { setAddingKey(false); setKey(''); }}>{tr("Hủy")}</button><button className="button primary" disabled={keyBusy || key.trim().length < 20} onClick={saveKey}>{keyBusy ? <LoaderCircle size={15} className="spin" /> : <LockKeyhole size={14} />}{tr("Lưu local và sử dụng")}</button></div></div>}
      {error && <div className="modal-error" role="alert">{error}</div>}
      <div className="key-security"><ShieldCheck size={17} /><p>{tr("Key được mã hóa trong IndexedDB và chỉ gửi trực tiếp tới provider đã chọn, không gửi đến backend OCR. Tạm dừng hoặc gỡ key tại đây chỉ áp dụng cho ứng dụng; để thu hồi token, mở trang quản lý key của provider.")}</p></div>

    </div></section> : <>
        <SplitPane axis="columns" label={tr("Đổi độ rộng vùng chính và bảng model")} storageKey="arabic-ocr-layout-columns" className="studio-grid" defaultRatio={.7} minFirst={300} minSecond={230}>
          <SplitPane key={mode} axis="rows" label={tr("Đổi chiều cao input và output")} storageKey={`arabic-ocr-layout-rows-${mode}`} className={`editor-column ${isEvaluation ? 'evaluation-mode' : ''}`} defaultRatio={isEvaluation ? .7 : .51} minFirst={180} minSecond={155}>
            <section className="input-panel" aria-label={tr("Đầu vào")}>
              <WorkspaceInput mode={mode} workspace={workspace} preview={preview} busy={busy}
                sourceChanged={setSource} candidateChanged={setCandidate} referenceChanged={setReference}
                filesAdded={addFiles} fileSelected={setSelectedFile} fileRemoved={index => { setFiles(current => current.filter((_, i) => i !== index)); setSelectedFile(0); }}
                importText={importSource} />
              <div className="run-toolbar"><div className="run-info"><span className={`status-dot ${busy ? 'orange' : 'green'}`} /><span>{busy ? `Đang xử lý · ${elapsed}s` : plan === 'custom' ? tr("Cấu hình tùy chỉnh") : `${planInfo[plan].name} plan`}</span>{mode === 'ocr' && !files.length && <button className="sample-link" onClick={sample} disabled={busy}>{tr("Thử văn bản mẫu")}</button>}</div>{busy ? <button className="button secondary" onClick={cancel} disabled={submitting}><LoaderCircle className="spin" size={15} />{tr("Dừng xử lý")}</button> : <button className="button primary" onClick={run} disabled={!config || !session}><Sparkles size={15} />{isEvaluation ? tr("Chạy đánh giá") : mode === 'translate' ? tr("Dịch văn bản") : mode === 'ocr_translate' ? tr("OCR và dịch") : tr("Chạy nhận dạng")}</button>}</div>
            </section>

            <WorkspaceOutput mode={mode} workspace={workspace} busy={busy} elapsed={elapsed}
              showCost={preferences.show_cost} onTab={setTab} onText={setOutput} onTranslation={setTranslation} copy={copy} download={download} />
          </SplitPane>

          <aside className="settings-column" aria-label={tr("Cấu hình pipeline")}>
            <div className="settings-tabs" role="tablist" aria-label={tr("Cấu hình và lịch sử")}><button id="settings-tab" role="tab" aria-selected={settingsTab === 'settings'} aria-controls="settings-content" className={settingsTab === 'settings' ? 'selected' : ''} onClick={() => setSettingsTab('settings')}>{tr("Cài đặt")}</button><button id="history-tab" role="tab" aria-selected={settingsTab === 'history'} aria-controls="settings-content" className={settingsTab === 'history' ? 'selected' : ''} onClick={() => setSettingsTab('history')}>{tr("Lịch sử")}{history.length > 0 && <span>{history.length}</span>}</button></div>
            <div className="settings-content" id="settings-content" role="tabpanel" aria-labelledby={settingsTab === 'settings' ? 'settings-tab' : 'history-tab'}>
              {settingsTab === 'history' ? <div className="history-panel"><h2>{tr("Tác vụ trong phiên")}</h2><p>{tr("Input và output được lưu để mở lại sau khi tải lại trang.")}</p>{history.length ? <div className="history-list">{history.map(item => <div className="history-row" key={item.id}><button disabled={busy} onClick={() => void openHistory(item)}><span className="history-icon"><FileText size={17} /></span><span>{item.result?.outputs?.[0]?.name || tr("Tác vụ xử lý")}<small>{modes.find(entry => entry.id === item.mode)?.label || 'OCR'} · {item.status === 'completed' ? tr("Hoàn tất") : item.status === 'failed' ? tr("Có lỗi") : tr("Đã dừng")}</small></span><ChevronRight size={14} /></button><button className="icon-button" aria-label={tr("Xóa tác vụ đã lưu")} disabled={['uploading', 'queued', 'running'].includes(item.status)} onClick={() => void deleteHistory(item.id)}><Trash2 size={15} /></button></div>)}</div> : <div className="history-empty"><FileText size={28} strokeWidth={1.2} /><h3>{tr("Chưa có tác vụ nào")}</h3><p>{tr("Các lần xử lý sẽ xuất hiện tại đây.")}</p></div>}</div> : <div className="settings-body">
                {usesOcrPlan && <div className="settings-group">
                  <div className="setting-label"><label>{tr("Plan xử lý")}</label><span className={`model-count ${plan === 'custom' ? 'custom' : ''}`}>{plan === 'custom' ? tr("Tùy chỉnh") : planInfo[plan].name}</span></div>
                  <div className="plan-picker">{plans.map(item => <button type="button" key={item} disabled={busy || !config} className={plan === item ? 'selected' : ''} aria-pressed={plan === item} onClick={() => selectPlan(item)}>{planInfo[item].name}</button>)}</div>
                  <p className="setting-help">{plan === 'custom' ? tr("Model đã được điều chỉnh riêng.") : planInfo[plan].description}</p>
                </div>}
                {isTranslation && <div className="settings-group">
                  <h3 className="settings-section-title">{tr("Dịch thuật")}</h3>
                  <label className="field-label" htmlFor="target">{tr("Ngôn ngữ đích")}</label>
                  <div className="select-wrap"><select id="target" value={target} disabled={busy} onChange={event => setTarget(event.target.value)}>{languages.map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select><ChevronDown size={14} /></div>
                  {mode !== 'evaluate_translation' && <>
                    <label className="field-label spaced" htmlFor="translation-mode">{tr("Chế độ dịch")}</label>
                    <div className="select-wrap"><select id="translation-mode" value={translationMode} disabled={busy} onChange={event => setTranslationMode(event.target.value)}><option value="verified">{tr("Verified · có kiểm chứng")}</option><option value="fast" disabled={inferUnclear}>{tr("Fast · chỉ dùng local")}</option></select><ChevronDown size={14} /></div>
                  </>}
                </div>}
                {showOcrModels && <div className="settings-group">
                  <PreprocessPicker value={preprocessMethod} onChange={setPreprocessMethod} disabled={busy} />
                </div>}
                <div className="settings-group">
                  <h3 className="settings-section-title">{tr("Tùy chọn xử lý")}</h3>
                  {showOcrModels && <>
                    <label className="field-label" htmlFor="document-mode">{tr("Đọc tài liệu")}</label>
                    <div className="select-wrap"><select id="document-mode" value={documentMode} disabled={busy} onChange={event => setDocumentMode(event.target.value)}><option value="mixed">{tr("Mixed · ưu tiên text có sẵn")}</option><option value="full-ocr">{tr("Full OCR · đọc toàn bộ trang")}</option></select><ChevronDown size={14} /></div>
                    <label className="toggle-field"><span><strong>Evolutionary prompting</strong><small>{tr("Blind pass, forensic và kiểm chứng cuối")}</small></span><input type="checkbox" role="switch" checked={evolution} disabled={busy} onChange={event => setEvolution(event.target.checked)} /><span className="toggle-track" /></label>
                  </>}
                  <label className="toggle-field"><span><strong>{tr("Suy đoán phần khó đọc theo ngữ cảnh")}</strong><small>{tr("Thay đổi prompt OCR, dịch và đánh giá để điền từ có khả năng phù hợp. Nội dung suy đoán có thể sai.")}</small></span><input type="checkbox" role="switch" checked={inferUnclear} disabled={busy} onChange={event => { setInferUnclear(event.target.checked); if (event.target.checked) setTranslationMode('verified'); }} /><span className="toggle-track" /></label>
                </div>
                <div className="settings-group">
                  <div className="setting-label"><label>{tr("Mô hình")}</label>{usesOcrPlan && <button type="button" className="reset-models" onClick={() => selectPlan(basePlan)} disabled={busy || !config} title={tr("Khôi phục model của plan đã chọn")}>{tr("Đặt lại")}</button>}</div>
                  {showAnyModel && <ModelSearchToggle search={search} disabled={busy || !config} />}
                  <div className="model-fields">
                    {showOcrModels && roles.slice(0, advanced ? roles.length : 6).map(([role, label, description]) => <div className="model-field" key={role}><span className="model-label" title={description}>{label}</span><ModelSelect label={label} role={role} value={models[role] ?? ''} restrict options={ocrOptions} disabled={busy || !config} onChange={value => setModels(current => ({ ...current, [role]: value }))} /></div>)}
                    {showEvalOcrModels && roles.filter(([role]) => role.startsWith('mark_')).map(([role, label, description]) => <div className="model-field" key={role}><span className="model-label" title={description}>{label}</span><ModelSelect label={label} role={role} value={models[role] ?? ''} restrict options={ocrOptions} disabled={busy || !config} onChange={value => setModels(current => ({ ...current, [role]: value }))} /></div>)}
                    {showJudgeModel && <div className="model-field"><span className="model-label">Translation judge</span><ModelSelect label="Translation judge" role="translation_judge" value={models.translation_judge ?? ''} restrict options={judgeOptions} disabled={busy || !config} onChange={value => setModels(current => ({ ...current, translation_judge: value }))} /></div>}
                  </div>
                  {!showAnyModel && <p className="setting-help">{tr("Chế độ Fast chỉ dùng mô hình dịch cục bộ theo ngôn ngữ, không gọi API ngoài.")}</p>}
                  {showOcrModels && <button type="button" className="advanced-toggle" onClick={() => setAdvanced(!advanced)} aria-expanded={advanced}>{advanced ? tr("Thu gọn cài đặt nâng cao") : tr("Cài đặt nâng cao")}<ChevronDown size={14} className={advanced ? 'rotated' : ''} /></button>}
                </div>
                {config && !config.local_models_installed && (plan === 'free' || isTranslation && mode !== 'evaluate_translation') && <div className="local-warning"><CircleHelp size={15} /><span>{tr("Cần bật local models và weights để dùng nhánh xử lý này.")} <button onClick={() => setHelpOpen(true)}>{tr("Xem hướng dẫn")}</button></span></div>}
                <div className="settings-note"><LockKeyhole size={13} /><p>{tr("Key và lịch sử lưu trong trình duyệt. Backend chỉ giữ dữ liệu tạm khi xử lý; OpenRouter được gọi trực tiếp từ trình duyệt.")}</p></div>
              </div>}
            </div>
          </aside>
        </SplitPane>
</>}      </main>
    </div>
    {toast && <div className="toast" role="status"><Check size={16} />{toast}</div>}
    {helpOpen && <div className="modal-backdrop" onClick={() => { if (!keyBusy) { setHelpOpen(false); } }}><section className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" onClick={event => event.stopPropagation()}><button className="modal-close icon-button" aria-label={tr("Đóng")} disabled={keyBusy} onClick={() => { setHelpOpen(false); }}><X size={19} /></button><><span className="modal-icon"><ScanLine size={24} /></span><div className="eyebrow">QUICK START</div><h2 id="modal-title">{tr("Từ tài liệu đến văn bản.")}</h2><div className="help-steps"><p><b>01</b><span>{tr("Chọn OCR, OCR + Dịch, chỉ dịch hoặc chế độ đánh giá từ thanh bên.")}</span></p><p><b>02</b><span>{tr("Thêm OpenRouter key. Tải tài liệu hoặc nhập văn bản đầu vào.")}</span></p><p><b>03</b><span>{tr("Chọn Free / Lite / High / Max. Sửa model sẽ chuyển sang Tùy chỉnh; chọn lại plan để khôi phục mặc định.")}</span></p><p><b>04</b><span>{tr("Chạy pipeline, chỉnh sửa kết quả, sao chép hoặc tải TXT / JSON.")}</span></p></div><div className="key-security"><CircleHelp size={18} /><p>{tr("Free cần weights Nuqta đã fine-tune. Dịch cục bộ cần build WITH_LOCAL_MODELS=true. Điểm đánh giá bởi model là ước lượng; WER/CER chính xác cần bản chuẩn do con người kiểm tra. Xem README.web.vi.md trong repo để cài đặt.")}</p></div><button className="button primary full-width" onClick={() => setHelpOpen(false)}>{tr("Bắt đầu")}<ArrowRight size={15} /></button></></section></div>}
  </div></LanguageContext.Provider>;
}
