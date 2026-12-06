import { useEffect, useState } from "react";
import type { AskApi } from "../api";
import type { ConfigInfo, HealthInfo } from "../types";

/** Loads `/api/health` and `/api/config` once, for the corpus note and the settings. */
export function useBackend(api: AskApi) {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [configInfo, setConfigInfo] = useState<ConfigInfo | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let alive = true;
    api
      .health()
      .then((info) => alive && setHealth(info))
      .catch(() => alive && setOffline(true));
    api
      .config()
      .then((info) => alive && setConfigInfo(info))
      .catch(() => alive && setOffline(true));
    return () => {
      alive = false;
    };
  }, [api]);

  return { health, configInfo, offline };
}
