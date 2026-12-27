import { useState, type SetStateAction } from 'react';
import type { Mode } from './config';
import { createWorkspaces, type Workspace } from './workspace';

export default function useWorkspaces(mode: Mode) {
  const [workspaces, setWorkspaces] = useState(createWorkspaces);
  function field<K extends keyof Workspace>(key: K) {
    const setValue = (value: SetStateAction<Workspace[K]>) => setWorkspaces(current => ({
      ...current,
      [mode]: { ...current[mode], [key]: typeof value === 'function' ? (value as (previous: Workspace[K]) => Workspace[K])(current[mode][key]) : value },
    }));
    return [workspaces[mode][key], setValue] as const;
  }
  function replace(target: Mode, value: Workspace | ((current: Workspace) => Workspace)) {
    setWorkspaces(current => ({ ...current, [target]: typeof value === 'function' ? value(current[target]) : value }));
  }
  return { workspace: workspaces[mode], field, replace };
}
