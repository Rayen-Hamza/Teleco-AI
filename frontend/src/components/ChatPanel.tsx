import { useEffect, useRef } from "react";
import type { Message } from "../hooks/useAsk";
import { MessageBubble } from "./MessageBubble";

interface Props {
  messages: Message[];
  selectedId: number | null;
  onSelect: (messageId: number, sectionId: string | null) => void;
  onRetry: (message: Message) => void;
}

/** The conversation thread; scrolls to the newest turn. */
export function ChatPanel({ messages, selectedId, onSelect, onRetry }: Props) {
  const end = useRef<HTMLDivElement>(null);
  const count = messages.length;

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [count]);

  return (
    <div className="thread">
      {messages.map((message) => (
        <MessageBubble
          key={message.id}
          message={message}
          selected={message.id === selectedId && messages.length > 1}
          onSelect={(sectionId) => onSelect(message.id, sectionId)}
          onRetry={() => onRetry(message)}
        />
      ))}
      <div ref={end} />
    </div>
  );
}
