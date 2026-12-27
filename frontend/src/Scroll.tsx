import type { HTMLAttributes, ReactNode } from 'react';

type Props = HTMLAttributes<HTMLDivElement> & {
  children: ReactNode;
  label: string;
  axis?: 'vertical' | 'horizontal' | 'both';
};

/** Native scrolling starts only after the parent's available space is exhausted. */
export default function Scroll({ children, label, axis = 'vertical', className = '', ...props }: Props) {
  return <div {...props} className={`scroll-viewport ${className}`} data-axis={axis} role="region" aria-label={label} tabIndex={0}>{children}</div>;
}
