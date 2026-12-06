import type { HealthInfo } from "../types";
import { CorpusNote } from "./Hero";
import { Plus } from "./icons";

interface Props {
  health: HealthInfo | null;
  offline: boolean;
  mock: boolean;
  onNewChat: (() => void) | null;
}

/** DeepSeek `top-bar-light`: wordmark left, corpus note and ghost action right, no rule. */
export function TopBar({ health, offline, mock, onNewChat }: Props) {
  return (
    <header className="topbar">
      <span className="wordmark">
        <span className="wordmark__dot" />
        5G Spec Assistant
      </span>
      <span className="topbar__corpus">
        {(health || offline) && <CorpusNote health={health} offline={offline} />}
        {mock && <span className="badge">mock data</span>}
      </span>
      {onNewChat && (
        <button type="button" className="ghost" onClick={onNewChat}>
          <Plus /> New chat
        </button>
      )}
    </header>
  );
}
