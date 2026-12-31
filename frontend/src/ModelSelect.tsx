import { useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, ChevronDown } from 'lucide-react';
import type { ModelOption } from './config';
import { useUI } from './Locale';

export function filterModels(options: ModelOption[], query: string) {
  const terms = query.toLowerCase().trim().split(/\s+/);
  return options.filter(option => terms.every(term => `${option.id} ${option.note ?? ''}`.toLowerCase().includes(term)));
}

export default function ModelSelect({ label, role, value, options, disabled, onChange, restrict = false }: {
  restrict?: boolean;
  label: string; role: string; value: string; options: ModelOption[]; disabled?: boolean; onChange: (value: string) => void;
}) {
  const id = useId();
  const tr = useUI();
  const input = useRef<HTMLInputElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState<string | null>(null);
  const [active, setActive] = useState(-1);
  const [position, setPosition] = useState({ left: 0, top: 0, width: 0, maxHeight: 240 });
  const allowed = (option: ModelOption) => !option.roles || option.roles.includes(role);
  const filtered = filterModels(options.filter(allowed), query ?? '');
  useEffect(() => {
    if (!open) return;
    const place = () => {
      const rect = wrap.current!.getBoundingClientRect();
      setPosition({ left: rect.left, top: rect.bottom + 4, width: rect.width, maxHeight: Math.max(70, Math.min(260, window.innerHeight - rect.bottom - 12)) });
    };
    place();
    window.addEventListener('resize', place);
    window.addEventListener('scroll', place, true);
    return () => { window.removeEventListener('resize', place); window.removeEventListener('scroll', place, true); };
  }, [open]);
  useEffect(() => { list.current?.querySelector('[data-active="true"]')?.scrollIntoView({ block: 'nearest' }); }, [active]);
  function choose(option: ModelOption) {
    if (!allowed(option)) return;
    onChange(option.id); setQuery(null); setOpen(false); setActive(-1);
  }
  return <div className="model-input-wrap" ref={wrap}>
    <input ref={input} role="combobox" aria-label={label} aria-autocomplete="list" aria-expanded={open && !disabled} aria-controls={`${id}-list`} aria-activedescendant={open && active >= 0 ? `${id}-${active}` : undefined}
      value={query ?? (value === 'app/free-auto' ? 'Free models · Auto' : value)} title={value} disabled={disabled} autoComplete="off" spellCheck={false}
      onFocus={() => { setOpen(true); setQuery(null); setActive(-1); input.current?.select(); }}
      onClick={() => setOpen(true)}
      onBlur={() => { setOpen(false); setQuery(null); }}
      onChange={event => { setQuery(event.target.value); if (!restrict) onChange(event.target.value); setOpen(true); setActive(-1); }}
      onKeyDown={event => {
        if (event.key === 'Escape') { setOpen(false); setQuery(null); return; }
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
          event.preventDefault(); setOpen(true);
          const direction = event.key === 'ArrowDown' ? 1 : -1;
          let next = active;
          for (let n = 0; n < filtered.length; n++) {
            next = (next + direction + filtered.length) % filtered.length;
            if (allowed(filtered[next])) { setActive(next); break; }
          }
        }
        if (event.key === 'Enter' && open && filtered.length) { event.preventDefault(); choose(filtered[active] ?? filtered[0]); }
      }} />
    <button type="button" className="model-dropdown-toggle" aria-label={`Danh sách ${label}`} disabled={disabled} tabIndex={-1}
      onMouseDown={event => event.preventDefault()} onClick={() => { if (document.activeElement !== input.current) input.current?.focus(); else setOpen(!open); setQuery(null); setActive(-1); }}><ChevronDown size={13} /></button>
    {open && !disabled && createPortal(<div ref={list} id={`${id}-list`} className="model-dropdown" role="listbox" aria-label={`Model cho ${label}`} style={position} onMouseDown={event => event.preventDefault()}>
      <div className="model-dropdown-caption">{filtered.length} model · Gõ để tìm kiếm</div>
      {filtered.map((option, index) => <div key={option.id} id={`${id}-${index}`} role="option" aria-selected={value === option.id} aria-disabled={!allowed(option)} data-active={active === index}
        className="model-option" onMouseEnter={() => setActive(index)} onClick={() => choose(option)}>
        <span><span>{option.id === 'app/free-auto' ? 'Free models · Auto' : option.id}</span><small>{option.note ?? 'OpenRouter'}</small></span>{value === option.id && <Check size={13} />}
      </div>)}
      {!filtered.length && <p className="model-no-results">{restrict ? tr('Không có model phù hợp.') : 'Không tìm thấy. Có thể nhập ID OpenRouter riêng và nhấn Tab để dùng.'}</p>}
    </div>, document.body)}
  </div>;
}
