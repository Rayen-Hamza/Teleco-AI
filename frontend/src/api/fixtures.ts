import { DEFAULTS } from "../lib/defaults";
import type { Chunk, ConfigInfo, HealthInfo, Spec } from "../types";

// Offline fixtures for MockAskApi (VITE_MOCK=1). Texts are short paraphrases, not spec quotes.

export const REFUSAL = "I could not find this information in the documents.";

export const CONFIG_INFO: ConfigInfo = {
  defaults: DEFAULTS,
  options: {
    search: { kind: "choice", choices: ["hybrid", "dense", "bm25"], min: null, max: null, nullable: false },
    rerank: { kind: "bool", choices: null, min: null, max: null, nullable: false },
    router: { kind: "choice", choices: ["keyword", "llm", "none"], min: null, max: null, nullable: false },
    decompose: { kind: "bool", choices: null, min: null, max: null, nullable: false },
    expand_parents: { kind: "bool", choices: null, min: null, max: null, nullable: false },
    prompt: { kind: "choice", choices: ["strict", "paper"], min: null, max: null, nullable: false },
    k: { kind: "int", choices: null, min: 1, max: 20, nullable: false },
    candidates: { kind: "int", choices: null, min: 5, max: 100, nullable: false },
    max_per_section: { kind: "int", choices: null, min: 1, max: null, nullable: true },
  },
};

export const HEALTH: HealthInfo = {
  status: "ok",
  chunks: 7689,
  detail: null,
  specs: [
    { spec: "23.501", version: "18.12.0", release: "Rel-18", title: "System architecture for the 5G System (5GS); Stage 2" },
    { spec: "24.501", version: "18.14.0", release: "Rel-18", title: "Non-Access-Stratum (NAS) protocol for 5G System (5GS); Stage 3" },
  ],
};

function chunk(spec: Spec, section: string, title: string, path: string[], text: string): Chunk {
  return {
    chunk_id: `${spec}:${section}:0`,
    section_id: `${spec}:${section}`,
    spec,
    version: spec === "23.501" ? "18.12.0" : "18.14.0",
    release: "Rel-18",
    section,
    title,
    path,
    parent: section.includes(".") ? section.slice(0, section.lastIndexOf(".")) : null,
    text,
  };
}

export const CAUSE9_CHUNKS: Chunk[] = [
  chunk("24.501", "A.1", "Causes related to UE identification", ["Annex A (informative): Cause values for 5GS mobility management", "A.1 Causes related to UE identification"],
    "Cause #9 – UE identity cannot be derived by the network. This 5GMM cause is sent to the UE when the network cannot derive the identity of the UE from the 5G-GUTI or 5G-S-TMSI, for instance because no matching identity or context exists in the network. Cause #10 – Implicitly de-registered. This cause is sent when the network has implicitly de-registered the UE."),
  chunk("24.501", "4.4.4.3", "Integrity checking of NAS signalling messages in the AMF", ["4 General", "4.4 NAS security", "4.4.4 Integrity protection of NAS signalling messages", "4.4.4.3 Integrity checking of NAS signalling messages in the AMF"],
    "Except for a limited set of messages, the AMF shall not process NAS messages that fail the integrity check. When a REGISTRATION REQUEST fails the integrity check and the UE identity cannot be derived, the network may respond with 5GMM cause #9 so that the UE starts a new registration with a fresh identity."),
  chunk("24.501", "5.5.1.2.5", "Initial registration not accepted by the network", ["5 Elementary procedures for 5GS mobility management", "5.5 5GMM connection management procedures", "5.5.1.2 Registration procedure for initial registration", "5.5.1.2.5 Initial registration not accepted by the network"],
    "If the initial registration request cannot be accepted, the AMF sends a REGISTRATION REJECT message including an appropriate 5GMM cause value. On receipt of cause #9, the UE deletes its 5G-GUTI, enters 5GMM-DEREGISTERED and may then perform a new initial registration."),
  chunk("23.501", "5.9.4", "5G Globally Unique Temporary Identifier", ["5 High level features", "5.9 Identifiers", "5.9.4 5G Globally Unique Temporary Identifier"],
    "The AMF allocates a 5G-GUTI to the UE that is common to both 3GPP and non-3GPP access. The 5G-S-TMSI is the shortened form of the GUTI used for more efficient radio signalling, for example during paging and service request."),
];

export const RRC_CHUNKS: Chunk[] = [
  chunk("23.501", "5.4.1", "UE reachability in CM-IDLE", ["5 High level features", "5.4 Mobility management", "5.4.1 UE reachability in CM-IDLE"],
    "The AMF tracks UE reachability using the registration area and periodic registration timers. Paging is triggered by the AMF when downlink data or signalling is pending for a UE in CM-IDLE."),
  chunk("24.501", "5.3.1.1", "Establishment of the N1 NAS signalling connection", ["5 Elementary procedures for 5GS mobility management", "5.3 General on elementary 5GMM procedures", "5.3.1.1 Establishment of the N1 NAS signalling connection"],
    "When the UE in 5GMM-IDLE mode needs to transmit an initial NAS message, it requests the lower layers to establish an RRC connection. Radio resource control procedures themselves are outside the scope of this specification."),
];
