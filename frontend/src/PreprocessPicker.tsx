import { useState } from 'react';
import { useUI } from './Locale';

const methods = [
  { id: 'paper', label: 'Nền sạch', hint: 'Làm trắng nền giấy và tăng độ nét của chữ viết tay.' },
  { id: 'classic', label: 'Cổ điển', hint: 'Tăng tương phản theo vùng, giữ các mức xám của nét mờ.' },
  { id: 'color', label: 'Giữ màu', hint: 'Cân bằng nền giấy, giữ màu mực và con dấu.' },
] as const;
export type PreprocessMethod = typeof methods[number]['id'];
export const defaultMethod = methods[0].id;
export function storedMethod(value: unknown): PreprocessMethod {
  return methods.find(method => method.id === value)?.id ?? 'classic';
}

type Props = {
  value: PreprocessMethod;
  onChange: (method: PreprocessMethod) => void;
  disabled: boolean;
};

export default function PreprocessPicker({ value, onChange, disabled }: Props) {
  const tr = useUI();
  const [printed, setPrinted] = useState(false);
  const sample = tr(printed ? 'Mẫu chữ in' : 'Mẫu viết tay');
  const current = methods.find(method => method.id === value)!;
  return <fieldset className="preprocess-picker">
    <legend>{tr('Tiền xử lý ảnh')}</legend>
    <div className="preprocess-choices">
      {methods.map(({ id, label }) => <label key={id}>
        <input type="radio" name="preprocess_method" value={id} checked={value === id}
          disabled={disabled} onChange={() => onChange(id)} />
        <span>{tr(label)}</span>
      </label>)}
    </div>
    <figure>
      <img width="590" height="168" src={`/preprocess/sample_${printed ? 2 : 1}-${value}.webp`}
        alt={`${sample} · ${tr(current.label)}`} />
      <figcaption>
        <span>{sample}</span>
        <button type="button" onClick={() => setPrinted(!printed)}>
          {tr(printed ? 'Xem chữ viết tay' : 'Xem chữ in')}
        </button>
      </figcaption>
    </figure>
    <p aria-live="polite">{tr(current.hint)}</p>
  </fieldset>;
}
