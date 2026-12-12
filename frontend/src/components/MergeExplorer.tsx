import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { motion } from "framer-motion";
import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  LoaderCircle,
  Pause,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  X,
  XCircle,
} from "lucide-react";
import { tokenizeText } from "../api/tokenizer";
import type { TokenDetail } from "../api/tokenizer";
import {
  getTrainingStep,
  getTrainingTraceSummary,
  searchTrainingTokens,
} from "../api/training-trace";
import type {
  TokenLookup,
  TrainingStep,
  TrainingTraceSummary,
} from "../api/training-trace";

type EngineStatus = "idle" | "waiting" | "loading" | "ready" | "error";

function bytesToHex(bytes: number[]): string {
  return bytes.map((byte) => byte.toString(16).padStart(2, "0")).join(" ");
}

function SequenceDisplay({
  tokenIds,
  selectedPair,
  mergedId,
}: {
  tokenIds: number[];
  selectedPair?: [number, number];
  mergedId?: number;
}) {
  return (
    <div className="sequence-ids">
      {tokenIds.length === 0 ? (
        <span className="sequence-empty">empty sequence</span>
      ) : (
        tokenIds.map((tokenId, index) => {
          const partOfPair =
            selectedPair &&
            (tokenId === selectedPair[0] ||
              (index > 0 && tokenIds[index - 1] === selectedPair[0])) &&
            (tokenId === selectedPair[1] ||
              (index + 1 < tokenIds.length && tokenIds[index + 1] === selectedPair[1]));
          return (
            <span
              className={`sequence-id${partOfPair ? " pair-highlight" : ""}${tokenId === mergedId ? " merged-highlight" : ""}`}
              key={`${index}-${tokenId}`}
            >
              {tokenId}
            </span>
          );
        })
      )}
    </div>
  );
}

function TokenStream({ tokens }: { tokens: TokenDetail[] }) {
  return (
    <div className="token-stream text-level-stream">
      {tokens.map((token, index) => {
        const hue = (index * 137.508 + 82) % 360;
        const tooltip = token.parents
          ? `Immediate parents\nID ${token.parents[0].token_id}: ${JSON.stringify(token.parents[0].display)}\nID ${token.parents[1].token_id}: ${JSON.stringify(token.parents[1].display)}`
          : `Base byte ${token.raw_bytes[0] ?? "—"} (0x${(token.raw_bytes[0] ?? 0).toString(16).padStart(2, "0")}) · ${JSON.stringify(token.display)}`;
        return (
          <div
            className="token-chip"
            key={`${index}-${token.token_id}`}
            style={{ "--token-hue": `${hue}` } as CSSProperties}
            title={tooltip}
          >
            <span className="token-chip-text">{token.display}</span>
            <span className="token-chip-id">{token.token_id}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function MergeExplorer({
  onEngineStatusChange,
}: {
  onEngineStatusChange: (status: EngineStatus) => void;
}) {
  const [summary, setSummary] = useState<TrainingTraceSummary | null>(null);
  const [summaryError, setSummaryError] = useState("");
  const [currentStep, setCurrentStep] = useState(-1);
  const [step, setStep] = useState<TrainingStep | null>(null);
  const [stepLoading, setStepLoading] = useState(false);
  const [stepError, setStepError] = useState("");
  const [selectedSequence, setSelectedSequence] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [sampleText, setSampleText] = useState(
    "Good morning, ByteForge. Watch frequent byte pairs grow into larger tokens.",
  );
  const [sampleTokens, setSampleTokens] = useState<TokenDetail[] | null>(null);
  const [sampleError, setSampleError] = useState("");
  const [sampleLoading, setSampleLoading] = useState(false);
  const [tokenQuery, setTokenQuery] = useState("");
  const [tokenMatches, setTokenMatches] = useState<TokenLookup[]>([]);
  const [selectedToken, setSelectedToken] = useState<TokenLookup | null>(null);
  const [tokenHistory, setTokenHistory] = useState<TokenLookup[]>([]);
  const [tokenSearchLoading, setTokenSearchLoading] = useState(false);
  const [tokenSearchError, setTokenSearchError] = useState("");
  const [tokenSearchSubmitted, setTokenSearchSubmitted] = useState(false);
  const stepRequestId = useRef(0);
  const sampleRequestId = useRef(0);
  const tokenRequestId = useRef(0);
  const tokenController = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void getTrainingTraceSummary(controller.signal)
      .then((data) => {
        setSummary(data);
        setSummaryError("");
        onEngineStatusChange("ready");
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setSummaryError(
            error instanceof Error ? error.message : "Could not load the training trace.",
          );
          onEngineStatusChange("error");
        }
      });
    return () => controller.abort();
  }, [onEngineStatusChange]);

  useEffect(() => {
    if (currentStep < 0 || !summary) {
      setStep(null);
      setStepError("");
      setStepLoading(false);
      return;
    }

    const controller = new AbortController();
    const requestId = ++stepRequestId.current;
    setStep(null);
    setStepError("");
    setStepLoading(true);
    void getTrainingStep(currentStep, controller.signal)
      .then((data) => {
        if (requestId !== stepRequestId.current) return;
        setStep(data);
        setSelectedSequence((selected) =>
          data.changed_sequence_indices.includes(selected)
            ? selected
            : (data.changed_sequence_indices[0] ?? selected),
        );
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted && requestId === stepRequestId.current) {
          setStepError(
            error instanceof Error ? error.message : "Could not load this merge step.",
          );
        }
      })
      .finally(() => {
        if (requestId === stepRequestId.current) setStepLoading(false);
      });
    return () => controller.abort();
  }, [currentStep, summary]);

  useEffect(() => {
    if (!summary || !isPlaying) return;
    if (currentStep >= summary.merge_count - 1) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(
      () => setCurrentStep((value) => Math.min(value + 1, summary.merge_count - 1)),
      1000 / playbackSpeed,
    );
    return () => window.clearInterval(timer);
  }, [currentStep, isPlaying, playbackSpeed, summary]);

  useEffect(() => {
    if (isPlaying && summary && currentStep >= summary.merge_count - 1) {
      setIsPlaying(false);
    }
  }, [currentStep, isPlaying, summary]);

  useEffect(() => {
    const requestId = ++sampleRequestId.current;
    if (!sampleText) {
      setSampleTokens(null);
      setSampleError("");
      setSampleLoading(false);
      return;
    }

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setSampleLoading(true);
      void tokenizeText(sampleText, controller.signal)
        .then(({ tokens }) => {
          if (requestId !== sampleRequestId.current) return;
          setSampleTokens(tokens);
          setSampleError("");
          onEngineStatusChange("ready");
        })
        .catch((error: unknown) => {
          if (!controller.signal.aborted && requestId === sampleRequestId.current) {
            setSampleTokens(null);
            setSampleError(
              error instanceof Error ? error.message : "Could not tokenize this sample.",
            );
            onEngineStatusChange("error");
          }
        })
        .finally(() => {
          if (!controller.signal.aborted && requestId === sampleRequestId.current) {
            setSampleLoading(false);
          }
        });
    }, 200);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [onEngineStatusChange, sampleText]);

  const sequenceIndex = useMemo(() => {
    if (!step || step.changed_sequence_indices.includes(selectedSequence)) {
      return selectedSequence;
    }
    return step.changed_sequence_indices[0] ?? selectedSequence;
  }, [selectedSequence, step]);

  const initialSequence = summary?.initial_sequences[sequenceIndex] ?? [];
  const sequenceBefore = step?.sequences_before[sequenceIndex] ?? initialSequence;
  const sequenceAfter = step?.sequences_after[sequenceIndex] ?? initialSequence;
  const selectedTrainingText = summary?.training_texts[sequenceIndex] ?? "";
  const currentMergeNumber = currentStep + 1;
  const remainingMerges = summary
    ? summary.merge_count - currentMergeNumber
    : 0;
  const currentVocabularySize = summary
    ? summary.initial_vocab_size + currentMergeNumber
    : 0;
  const replacementCount = step
    ? step.sequences_before.reduce(
        (total, sequence, index) =>
          total + sequence.length - step.sequences_after[index].length,
        0,
      )
    : 0;

  function resetTrace() {
    setIsPlaying(false);
    setCurrentStep(-1);
    setSelectedSequence(0);
  }

  async function lookupToken(query: string, pushHistory = false) {
    const normalized = query.trim();
    if (!normalized) {
      setTokenSearchError("Enter a token ID or token text to search.");
      setTokenSearchSubmitted(true);
      return;
    }
    if (/^-\d+$/.test(normalized)) {
      setTokenSearchError("Token IDs must be non-negative integers.");
      setTokenSearchSubmitted(true);
      return;
    }

    tokenController.current?.abort();
    const controller = new AbortController();
    tokenController.current = controller;
    const requestId = ++tokenRequestId.current;
    setTokenSearchLoading(true);
    setTokenSearchError("");
    setTokenSearchSubmitted(true);
    try {
      const result = await searchTrainingTokens(normalized, controller.signal);
      if (requestId !== tokenRequestId.current) return;
      setTokenMatches(result.matches);
      if (result.matches.length === 0) {
        setSelectedToken(null);
        if (!pushHistory) setTokenHistory([]);
      } else if (pushHistory) {
        const next = result.matches[0];
        if (
          !selectedToken ||
          selectedToken.token_id === next.token_id ||
          tokenHistory.some((item) => item.token_id === next.token_id)
        ) {
          setTokenSearchError("This merge history contains a repeated token; navigation stopped safely.");
          return;
        }
        setTokenHistory((history) => [...history, selectedToken]);
        setSelectedToken(next);
      } else {
        setTokenHistory([]);
        setSelectedToken(result.matches[0]);
      }
    } catch (error) {
      if (!controller.signal.aborted && requestId === tokenRequestId.current) {
        setTokenSearchError(error instanceof Error ? error.message : "Token search failed.");
        setTokenMatches([]);
        setSelectedToken(null);
        if (!pushHistory) setTokenHistory([]);
      }
    } finally {
      if (requestId === tokenRequestId.current) setTokenSearchLoading(false);
    }
  }

  function clearTokenSearch() {
    tokenController.current?.abort();
    tokenRequestId.current += 1;
    setTokenQuery("");
    setTokenMatches([]);
    setSelectedToken(null);
    setTokenHistory([]);
    setTokenSearchError("");
    setTokenSearchLoading(false);
    setTokenSearchSubmitted(false);
  }

  function goBackToken() {
    const previous = tokenHistory[tokenHistory.length - 1];
    if (!previous) return;
    tokenController.current?.abort();
    tokenRequestId.current += 1;
    setTokenSearchLoading(false);
    setTokenHistory((history) => history.slice(0, -1));
    setSelectedToken(previous);
    setTokenMatches([previous]);
    setTokenSearchError("");
  }

  return (
    <>
      <main className="workspace merge-workspace" id="merge-explorer">
        <div className="breadcrumb">
          <span>Workspace</span>
          <span className="crumb-slash">/</span>
          <strong>Merge explorer</strong>
        </div>
        <motion.div
          className="page-heading"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
        >
          <div>
            <div className="eyebrow">
              <Sparkles size={13} /> ACTUAL TRAINING TRACE
            </div>
            <h1>
              Merge <span>explorer</span>
            </h1>
            <p>Step through the pairs ByteForge really counted and merged.</p>
          </div>
          {summary && (
            <div className="trace-model-badge">
              <span>TRAINED VOCABULARY</span>
              <strong>{summary.actual_vocab_size} tokens</strong>
              <small>target {summary.target_vocab_size}</small>
            </div>
          )}
        </motion.div>

        {summaryError ? (
          <div className="trace-error panel" role="alert">
            <XCircle size={18} />
            <div>
              <strong>Could not load the training trace</strong>
              <span>{summaryError}</span>
            </div>
          </div>
        ) : !summary ? (
          <div className="trace-loading panel" role="status">
            <LoaderCircle className="loading-icon" size={18} /> Loading the real
            ByteForge training trace…
          </div>
        ) : (
          <>
            <section className="token-search-panel panel" aria-label="Token search">
              <form
                className="token-search-form"
                onSubmit={(event) => {
                  event.preventDefault();
                  void lookupToken(tokenQuery);
                }}
              >
                <label htmlFor="merge-token-search">
                  <span className="trace-overline">TOKEN SEARCH</span>
                  <small>Inspect a base byte or learned merge.</small>
                </label>
                <div className="token-search-control">
                  <Search size={16} aria-hidden="true" />
                  <input
                    id="merge-token-search"
                    value={tokenQuery}
                    onChange={(event) => setTokenQuery(event.target.value)}
                    placeholder="Token ID or text, e.g. 529 or ning"
                    aria-describedby="token-search-hint"
                    aria-invalid={Boolean(tokenSearchError)}
                  />
                  {tokenQuery && (
                    <button type="button" onClick={clearTokenSearch} aria-label="Clear token search" title="Clear search">
                      <X size={15} />
                    </button>
                  )}
                  <button className="token-search-submit" type="submit" disabled={tokenSearchLoading}>
                    {tokenSearchLoading ? <LoaderCircle className="loading-icon" size={15} /> : "Search"}
                  </button>
                </div>
                <span className="token-search-hint" id="token-search-hint">Enter submits · text search matches exact token bytes</span>
              </form>

              {(tokenSearchLoading || tokenSearchError || tokenSearchSubmitted) && (
                <div className={`token-search-result${tokenSearchError ? " has-error" : ""}`} aria-live="polite">
                  {tokenSearchLoading ? (
                    <span className="token-search-state"><LoaderCircle className="loading-icon" size={15} /> Looking up token in the trained vocabulary…</span>
                  ) : tokenSearchError ? (
                    <span className="token-search-state"><XCircle size={15} /> {tokenSearchError}</span>
                  ) : tokenMatches.length === 0 ? (
                    <span className="token-search-state">No token matched “{tokenQuery.trim()}”. Try an ID or exact token text.</span>
                  ) : (
                    <>
                      {tokenMatches.length > 1 && (
                        <div className="token-search-matches" aria-label="Ambiguous token matches">
                          <span>Multiple tokens have these bytes. Choose one:</span>
                          {tokenMatches.map((match) => (
                            <button
                              type="button"
                              className={selectedToken?.token_id === match.token_id ? "active" : ""}
                              key={match.token_id}
                              onClick={() => { setSelectedToken(match); setTokenHistory([]); }}
                            >
                              <code>{match.token_id}</code><span>{match.display || "(empty)"}</span>
                            </button>
                          ))}
                        </div>
                      )}
                      {selectedToken && (
                        <div className="token-search-detail">
                          <div className="token-search-detail-heading">
                            <div>
                              <span className="trace-overline">{selectedToken.is_base ? "BASE BYTE TOKEN" : `LEARNED TOKEN · MERGE ${selectedToken.merge_number}`}</span>
                              <strong>{selectedToken.display || "(empty token)"}</strong>
                            </div>
                            <div className="token-history-actions">
                              {tokenHistory.length > 0 && <button type="button" onClick={goBackToken}><ArrowLeft size={13} /> Back</button>}
                              <span className={selectedToken.is_base ? "base-token-badge" : "learned-token-badge"}>{selectedToken.is_base ? "BASE" : "LEARNED"}</span>
                            </div>
                          </div>
                          <div className="token-search-fields">
                            <div><span>Token ID</span><code>{selectedToken.token_id}</code></div>
                            <div><span>Byte length</span><code>{selectedToken.raw_bytes.length} bytes</code></div>
                            <div className="token-search-bytes"><span>Raw bytes · hex</span><code>{bytesToHex(selectedToken.raw_bytes) || "—"}</code></div>
                          </div>
                          {selectedToken.is_base ? (
                            <p className="token-base-note">This is one original byte from the initial vocabulary. Base tokens have no merge history.</p>
                          ) : (
                            <div className="token-merge-history">
                              <div><span>Merge frequency</span><strong>{selectedToken.frequency?.toLocaleString() ?? "Unavailable"}</strong></div>
                              {selectedToken.left_id !== null && selectedToken.right_id !== null ? (
                                <>
                                  <div className="token-children"><span>Created from</span>
                                    <button type="button" onClick={() => void lookupToken(String(selectedToken.left_id), true)}><code>{selectedToken.left_id}</code><span>Left child</span></button>
                                    <b>+</b>
                                    <button type="button" onClick={() => void lookupToken(String(selectedToken.right_id), true)}><code>{selectedToken.right_id}</code><span>Right child</span></button>
                                  </div>
                                  <small>Child IDs open their own merge history. Back returns to the parent token.</small>
                                </>
                              ) : (
                                <small className="token-history-missing">Merge history is incomplete for this token.</small>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </section>

            <section className="trace-controls panel">
              <div className="trace-progress-copy">
                <div>
                  <span className="trace-overline">MERGE PROGRESS</span>
                  <strong>
                    {currentMergeNumber} <small>/ {summary.merge_count}</small>
                  </strong>
                </div>
                <span className="trace-progress-meta">
                  <b>{currentStep < 0 ? "Initial state" : `Merge ${currentMergeNumber}`}</b>
                  <i />
                  {Math.max(remainingMerges, 0)} remaining
                  <i />
                  {currentVocabularySize.toLocaleString()} vocab
                </span>
              </div>
              <div
                className="trace-progress-track"
                role="progressbar"
                aria-label="Training progress"
                aria-valuemin={0}
                aria-valuemax={summary.merge_count}
                aria-valuenow={currentMergeNumber}
              >
                <span style={{ width: `${summary.merge_count ? (currentMergeNumber / summary.merge_count) * 100 : 0}%` }} />
              </div>
              <input
                className="trace-range"
                type="range"
                min={0}
                max={summary.merge_count}
                value={currentMergeNumber}
                onChange={(event) => {
                  setIsPlaying(false);
                  setCurrentStep(Number(event.target.value) - 1);
                }}
                aria-label="Jump to merge step"
              />
              <div className="trace-control-row">
                <div className="trace-buttons">
                  <button
                    className="trace-icon-button"
                    onClick={() => {
                      setIsPlaying(false);
                      setCurrentStep((value) => Math.max(-1, value - 1));
                    }}
                    disabled={currentStep < 0}
                    aria-label="Previous merge"
                    title="Previous merge"
                  >
                    <ArrowLeft size={15} />
                  </button>
                  <button
                    className="trace-play-button"
                    onClick={() => {
                      if (currentStep >= summary.merge_count - 1) {
                        setCurrentStep(-1);
                      }
                      setIsPlaying((value) => !value);
                    }}
                    aria-label={isPlaying ? "Pause training playback" : "Play training merges"}
                    title={isPlaying ? "Pause playback" : "Play merges"}
                  >
                    {isPlaying ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
                    {isPlaying ? "Pause" : "Play"}
                  </button>
                  <button
                    className="trace-icon-button"
                    onClick={() => {
                      setIsPlaying(false);
                      setCurrentStep((value) =>
                        Math.min(summary.merge_count - 1, value + 1),
                      );
                    }}
                    disabled={currentStep >= summary.merge_count - 1}
                    aria-label="Next merge"
                    title="Next merge"
                  >
                    <ArrowRight size={15} />
                  </button>
                  <button className="trace-reset-button" onClick={resetTrace} title="Return to initial training state">
                    <RotateCcw size={13} /> Reset
                  </button>
                </div>
                <label className="speed-select">
                  <span>SPEED</span>
                  <select
                    value={playbackSpeed}
                    onChange={(event) => setPlaybackSpeed(Number(event.target.value))}
                  >
                    <option value={0.5}>0.5×</option>
                    <option value={1}>1×</option>
                    <option value={2}>2×</option>
                    <option value={4}>4×</option>
                  </select>
                  <ChevronDown size={12} />
                </label>
              </div>
            </section>

            {stepError ? (
              <div className="trace-error panel" role="alert">
                <XCircle size={18} />
                <div><strong>Step unavailable</strong><span>{stepError}</span></div>
              </div>
            ) : stepLoading ? (
              <div className="trace-loading panel" role="status">
                <LoaderCircle className="loading-icon" size={18} /> Loading recorded merge step…
              </div>
            ) : (
              <div className="merge-grid">
                <section className="pair-panel panel">
                  <div className="merge-panel-heading">
                    <div>
                      <span className="trace-overline">CORPUS-LEVEL COUNTS</span>
                      <h2>Most frequent pairs</h2>
                    </div>
                    {step && <span className="merge-rank">STEP {step.merge_number}</span>}
                  </div>
                  <p className="merge-panel-caption">
                    Frequencies are counted across all {summary.initial_sequences.length} training sequences.
                  </p>
                  {step ? (
                    <div className="pair-list">
                      {step.pair_frequencies.map((pair, index) => {
                        const selected =
                          pair.left_id === step.selected_left_id &&
                          pair.right_id === step.selected_right_id;
                        return (
                          <div className={`pair-row${selected ? " selected" : ""}`} key={`${pair.left_id}-${pair.right_id}`}>
                            <span className="pair-rank">{String(index + 1).padStart(2, "0")}</span>
                            <span className="pair-ids">{pair.left_id}<i>+</i>{pair.right_id}</span>
                            <span className="pair-frequency"><b>{pair.frequency.toLocaleString()}</b><small> occurrences</small></span>
                            {selected && <span className="selected-tag">SELECTED</span>}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="pair-empty">
                      <span className="pair-empty-glyph">01</span>
                      <strong>Ready to inspect the corpus</strong>
                      <span>Start playback to see actual pair counts and the trainer’s selected merge.</span>
                    </div>
                  )}
                </section>

                <section className="sequence-panel panel">
                  <div className="merge-panel-heading">
                    <div>
                      <span className="trace-overline">TRAINING SEQUENCE</span>
                      <h2>{currentStep < 0 ? "Initial byte IDs" : "Before and after"}</h2>
                    </div>
                    <label className="sequence-select">
                      <span>EXAMPLE</span>
                      <select
                        value={sequenceIndex}
                        onChange={(event) => setSelectedSequence(Number(event.target.value))}
                      >
                        {summary.training_texts.map((text, index) => (
                          <option value={index} key={index}>
                            {String(index + 1).padStart(2, "0")} · {text.slice(0, 18)}
                          </option>
                        ))}
                      </select>
                      <ChevronDown size={12} />
                    </label>
                  </div>
                  <p className="sequence-source">“{selectedTrainingText}”</p>
                  <div className="sequence-change-label">
                    <span>BEFORE <small>{sequenceBefore.length} tokens</small></span>
                    {step && <ArrowRight size={13} />}
                    {step && <span>AFTER <small>{sequenceAfter.length} tokens</small></span>}
                    {step && <span className="replacement-count">−{replacementCount} replacements</span>}
                  </div>
                  <SequenceDisplay
                    tokenIds={sequenceBefore}
                    selectedPair={step ? [step.selected_left_id, step.selected_right_id] : undefined}
                  />
                  {step && (
                    <>
                      <div className="sequence-transition"><span /></div>
                      <SequenceDisplay tokenIds={sequenceAfter} mergedId={step.new_id} />
                      <div className="changed-count">
                        <span>Pair <code>{step.selected_left_id} + {step.selected_right_id}</code> becomes token <code>{step.new_id}</code></span>
                        <span>Updated {step.changed_sequence_indices.length} of {step.sequences_before.length} sequences · {replacementCount} replacements</span>
                      </div>
                    </>
                  )}
                </section>
              </div>
            )}

            {step && step.changed_sequence_indices.length > 1 && (
              <details className="all-sequences panel">
                <summary>View all {step.changed_sequence_indices.length} updated corpus sequences</summary>
                <div className="all-sequence-list">
                  {step.changed_sequence_indices.map((index) => (
                    <div className="all-sequence-row" key={index}>
                      <span>EXAMPLE {String(index + 1).padStart(2, "0")}</span>
                      <SequenceDisplay
                        tokenIds={step.sequences_before[index]}
                        selectedPair={[step.selected_left_id, step.selected_right_id]}
                      />
                      <SequenceDisplay tokenIds={step.sequences_after[index]} mergedId={step.new_id} />
                    </div>
                  ))}
                </div>
              </details>
            )}

            <section className="text-level-panel panel">
              <div className="merge-panel-heading">
                <div>
                  <span className="trace-overline">TEXT-LEVEL TOKENIZATION</span>
                  <h2>Try the learned merges on a sentence</h2>
                </div>
                <span className="text-level-note">Single input · separate from corpus pair counts</span>
              </div>
              <textarea
                className="text-level-input"
                value={sampleText}
                onChange={(event) => setSampleText(event.target.value)}
                aria-label="Sample text for learned merge tokenization"
                spellCheck={false}
              />
              <div className="text-level-result">
                {sampleLoading ? (
                  <div className="text-level-state"><LoaderCircle className="loading-icon" size={15} /> Applying learned merge rules…</div>
                ) : sampleError ? (
                  <div className="text-level-state sample-error"><XCircle size={15} /> {sampleError}</div>
                ) : sampleTokens ? (
                  <>
                    <div className="text-level-count"><strong>{sampleTokens.length} tokens</strong> <i /> {new TextEncoder().encode(sampleText).length} UTF-8 bytes <span>· one sentence, not corpus-wide counts</span></div>
                    <TokenStream tokens={sampleTokens} />
                  </>
                ) : (
                  <div className="text-level-state">Enter text to tokenize with the trained ByteForge model.</div>
                )}
              </div>
            </section>
          </>
        )}
        <footer className="workspace-footer">
          <span>Deterministic trace · actual ByteForge trainer</span>
          <span><span className="footer-light" /> {summary?.merge_count ?? "—"} recorded merges</span>
        </footer>
      </main>

      <aside className="inspector merge-inspector">
        <div className="inspector-tabs">
          <button className="inspector-tab selected"><span className="tab-indicator" /> Merge details</button>
          <span className="inspector-mini-label">BPE TRAINING</span>
        </div>
        {step ? (
          <div className="merge-inspector-content" aria-live="polite">
            <span className="detail-label">SELECTED PAIR · MERGE {step.merge_number}</span>
            <div className="selected-pair-display">
              <code>{step.selected_left_id}</code><span>+</span><code>{step.selected_right_id}</code>
            </div>
            <div className="merge-detail-row"><span>Corpus frequency</span><strong>{step.pair_frequency.toLocaleString()}</strong></div>
            <div className="merge-detail-row"><span>New token ID</span><strong>{step.new_id}</strong></div>
            <div className="merge-detail-row"><span>Remaining merges</span><strong>{Math.max(remainingMerges, 0)}</strong></div>
            <div className="merge-byte-detail">
              <div><span>Result token bytes</span><small>{step.new_token_bytes.length} bytes</small></div>
              <code>{bytesToHex(step.new_token_bytes)}</code>
            </div>
            <div className="merge-byte-note">The new token is the exact concatenation of its left and right token bytes.</div>
          </div>
        ) : (
          <div className="inspector-empty merge-inspector-empty">
            <div className="detail-icon"><Sparkles size={17} /></div>
            <h3>Ready for the first merge</h3>
            <p>The selected pair, count, token ID, and exact bytes will appear here.</p>
          </div>
        )}
        <div className="inspector-divider" />
        <div className="inspector-section">
          <div className="inspector-section-heading"><span>TRAINING CONFIGURATION</span><ChevronDown size={14} /></div>
          <div className="reference-row"><span>Base tokens</span><strong>256</strong></div>
          <div className="reference-row"><span>Pair threshold</span><strong>{summary?.min_frequency ?? "—"}</strong></div>
          <div className="reference-row"><span>Stop condition</span><strong>{summary?.stopping_reason ?? "—"}</strong></div>
        </div>
        <div className="inspector-tip">
          <div className="tip-icon"><Sparkles size={14} /></div>
          <div><strong>Frequency is corpus-wide</strong><p>Counts combine adjacent pairs across the full training set. The sample text below uses the learned merges on one input only.</p></div>
        </div>
      </aside>
    </>
  );
}
