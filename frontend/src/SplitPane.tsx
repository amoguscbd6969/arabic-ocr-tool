import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';

type Props = {
  axis: 'columns' | 'rows';
  label: string;
  storageKey: string;
  className?: string;
  defaultRatio?: number;
  minFirst?: number;
  minSecond?: number;
  children: [ReactNode, ReactNode];
};
const HANDLE = 7;
export function splitLimits(available: number, minFirst: number, minSecond: number) {
  const space = Math.max(1, available - HANDLE);
  // On small windows, keep both panes usable even if their desired minima cannot fit.
  const scale = Math.min(1, space / Math.max(1, minFirst + minSecond));
  return { min: minFirst * scale / space, max: 1 - minSecond * scale / space };
}
export const clampSplit = (ratio: number, limits: { min: number; max: number }) => Math.max(limits.min, Math.min(limits.max, ratio));

export default function SplitPane({ axis, label, storageKey, className = '', defaultRatio = .5, minFirst = 180, minSecond = 160, children }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const [ratio, setRatio] = useState(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem(storageKey) : null;
      const value = saved === null ? defaultRatio : Number(saved);
      return Number.isFinite(value) && value > 0 && value < 1 ? value : defaultRatio;
    } catch { return defaultRatio; }
  });
  const current = useRef(ratio);
  const drag = useRef<{ id: number; position: number; ratio: number; space: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const limits = useRef({ min: 0, max: 1 });
  function measure() {
    const bounds = root.current?.getBoundingClientRect();
    const available = axis === 'columns' ? bounds?.width : bounds?.height;
    if (available) limits.current = splitLimits(available, minFirst, minSecond);
    return Math.max(1, (available ?? 1) - HANDLE);
  }
  function update(value: number, save = false) {
    const next = clampSplit(value, limits.current);
    current.current = next;
    setRatio(next);
    if (save) {
      try { window.localStorage.setItem(storageKey, String(next)); } catch { /* Layout still works without browser storage. */ }
    }
  }
  function finish() {
    if (!drag.current) return;
    drag.current = null;
    setDragging(false);
    document.documentElement.classList.remove(`resizing-${axis}`);
    update(current.current, true);
  }
  useEffect(() => {
    const observer = new ResizeObserver(() => { measure(); update(current.current); });
    if (root.current) observer.observe(root.current);
    return () => { observer.disconnect(); document.documentElement.classList.remove(`resizing-${axis}`); };
  }, [axis, minFirst, minSecond]);
  function start(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    event.preventDefault();
    const space = measure();
    drag.current = { id: event.pointerId, position: axis === 'columns' ? event.clientX : event.clientY, ratio: current.current, space };
    event.currentTarget.setPointerCapture(event.pointerId);
    event.currentTarget.focus();
    document.documentElement.classList.add(`resizing-${axis}`);
    setDragging(true);
  }
  function move(event: PointerEvent<HTMLDivElement>) {
    if (!drag.current || drag.current.id !== event.pointerId) return;
    const position = axis === 'columns' ? event.clientX : event.clientY;
    update(drag.current.ratio + (position - drag.current.position) / drag.current.space);
  }
  function keyboard(event: KeyboardEvent<HTMLDivElement>) {
    const backwards = axis === 'columns' ? 'ArrowLeft' : 'ArrowUp';
    const forwards = axis === 'columns' ? 'ArrowRight' : 'ArrowDown';
    if (![backwards, forwards, 'Home', 'End', 'Enter'].includes(event.key)) return;
    event.preventDefault(); measure();
    const step = event.shiftKey ? .1 : .025;
    update(event.key === 'Home' ? limits.current.min : event.key === 'End' ? limits.current.max : event.key === 'Enter' ? defaultRatio : current.current + (event.key === forwards ? step : -step), true);
  }
  const template = `minmax(0, ${ratio}fr) ${HANDLE}px minmax(0, ${1 - ratio}fr)`;
  const style: CSSProperties = axis === 'columns' ? { gridTemplateColumns: template } : { gridTemplateRows: template };
  return <div ref={root} className={`split-pane split-${axis} ${className} ${dragging ? 'is-resizing' : ''}`} style={style}>
    <div className="split-pane-child split-first">{children[0]}</div>
    <div role="separator" aria-label={label} aria-orientation={axis === 'columns' ? 'vertical' : 'horizontal'} aria-valuemin={Math.round(limits.current.min * 100)} aria-valuemax={Math.round(limits.current.max * 100)} aria-valuenow={Math.round(ratio * 100)} aria-valuetext={`${Math.round(ratio * 100)}% cho vùng đầu tiên`} tabIndex={0} className="split-handle" title="Kéo để đổi kích thước. Nhấp đúp hoặc nhấn Enter để đặt lại." onPointerDown={start} onPointerMove={move} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish} onDoubleClick={() => { measure(); update(defaultRatio, true); }} onKeyDown={keyboard}><span /></div>
    <div className="split-pane-child split-second">{children[1]}</div>
  </div>;
}
