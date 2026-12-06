import type { ReactNode } from "react";
import type { ConfigField, ConfigValue } from "../types";
import { Layers, Merge, Route, Split } from "./icons";

interface ChipSpec {
  field: ConfigField;
  icon: ReactNode;
  hint: string;
  label: (value: ConfigValue) => string;
  active: (value: ConfigValue) => boolean;
}

// The four most demo-worthy ablation flags, as composer chips.
export const CHIP_FIELDS: ChipSpec[] = [
  {
    field: "rerank", icon: <Layers />, label: () => "Rerank", active: (v) => v === true,
    hint: "Cross-encoder reranking of the fused candidate pool",
  },
  {
    field: "router", icon: <Route />, active: (v) => v !== "none",
    label: (v) => (v === "none" ? "No routing" : `Routing · ${String(v)}`),
    hint: "Route the question to TS 23.501, TS 24.501 or both before searching",
  },
  {
    field: "search", icon: <Merge />, active: (v) => v === "hybrid",
    label: (v) => (v === "hybrid" ? "Hybrid" : v === "dense" ? "Dense only" : "BM25 only"),
    hint: "Hybrid = dense vectors + BM25 fused with RRF; click to cycle",
  },
  {
    field: "decompose", icon: <Split />, label: () => "Decompose", active: (v) => v === true,
    hint: "Split multi-part questions into sub-queries",
  },
];
