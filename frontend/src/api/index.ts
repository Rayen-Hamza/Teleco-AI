// The single composition point: components and hooks receive `api`, never an implementation.
import type { AskApi } from "./AskApi";
import { HttpAskApi } from "./httpAskApi";
import { MockAskApi } from "./mockAskApi";

export const isMock = import.meta.env.VITE_MOCK === "1";

export const api: AskApi = isMock ? new MockAskApi() : new HttpAskApi();

export { ApiError, type AskApi } from "./AskApi";
