import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import SplitPane, { clampSplit, splitLimits } from './SplitPane';

describe('workspace split constraints', () => {
  it('keeps enough room for the main pane and model settings at the edges', () => {
    const limits = splitLimits(1007, 300, 230);
    expect(clampSplit(-1, limits)).toBe(.3);
    expect(clampSplit(2, limits)).toBe(.77);
    expect(clampSplit(.5, limits)).toBe(.5);
  });
  it('adapts minimum sizes on a small viewport without an inverted range', () => {
    const limits = splitLimits(207, 300, 230);
    expect(limits.min).toBeCloseTo(limits.max);
    expect(clampSplit(.9, limits)).toBeGreaterThan(0);
    expect(clampSplit(.9, limits)).toBeLessThan(1);
  });
  it.each(['columns', 'rows'] as const)('provides a focusable %s separator for mouse and keyboard resizing', axis => {
    const html = renderToStaticMarkup(<SplitPane axis={axis} label="Resize workspace" storageKey="test-layout"><div>Input</div><div>Output</div></SplitPane>);
    expect(html).toContain('role="separator"');
    expect(html).toContain(`aria-orientation="${axis === 'columns' ? 'vertical' : 'horizontal'}"`);
    expect(html).toContain('tabindex="0"');
    expect(html).toContain('Input');
    expect(html).toContain('Output');
  });
});
