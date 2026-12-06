import { useCallback, useRef, useState } from "react";
import type { AskApi } from "../api";
import { ApiError } from "../api";
import type { AnswerResult, PipelineConfig } from "../types";

export interface Message {
  id: number;
  question: string;
  config: PipelineConfig; // the config this question was asked with
  status: "pending" | "done" | "error";
  result?: AnswerResult;
  error?: string;
  ms?: number; // round-trip latency
}

/** Which message's sources are shown, and which section to scroll to and highlight. */
export interface Focus {
  messageId: number;
  sectionId: string | null;
  nonce: number; // bumps on every click, so re-clicking the same chip flashes again
}

/** Container state for the chat: questions, answers, and the focused source. */
export function useAsk(api: AskApi) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [focus, setFocus] = useState<Focus | null>(null);
  const nextId = useRef(1);
  const nonce = useRef(0);

  const update = (id: number, patch: Partial<Message>) =>
    setMessages((all) => all.map((m) => (m.id === id ? { ...m, ...patch } : m)));

  const select = useCallback((messageId: number, sectionId: string | null = null) => {
    nonce.current += 1;
    setFocus({ messageId, sectionId, nonce: nonce.current });
  }, []);

  const run = useCallback(
    async (id: number, question: string, config: PipelineConfig) => {
      const started = performance.now();
      try {
        const result = await api.ask(question, config);
        update(id, { status: "done", result, ms: performance.now() - started });
        select(id);
      } catch (error) {
        const detail = error instanceof ApiError ? error.detail : String(error);
        update(id, { status: "error", error: detail });
      }
    },
    [api, select],
  );

  const ask = useCallback(
    (question: string, config: PipelineConfig) => {
      const id = nextId.current++;
      setMessages((all) => [...all, { id, question, config, status: "pending" }]);
      void run(id, question, config);
    },
    [run],
  );

  const retry = useCallback(
    (message: Message) => {
      update(message.id, { status: "pending", error: undefined });
      void run(message.id, message.question, message.config);
    },
    [run],
  );

  const reset = useCallback(() => {
    setMessages([]);
    setFocus(null);
  }, []);

  const loading = messages.some((m) => m.status === "pending");
  return { messages, ask, retry, reset, loading, focus, select };
}
