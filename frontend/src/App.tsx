import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { motion } from "framer-motion";
import {
  ArrowDownToLine,
  ArrowUpRight,
  Braces,
  Check,
  ChevronDown,
  CircleHelp,
  Cpu,
  Database,
  Github,
  Layers3,
  LoaderCircle,
  Sparkles,
  WandSparkles,
  XCircle,
} from "lucide-react";
import { tokenizeText } from "./api/tokenizer";
import type { TokenDetail } from "./api/tokenizer";
import MergeExplorer from "./components/MergeExplorer";

type EngineStatus = "idle" | "waiting" | "loading" | "ready" | "error";
type PlaygroundView = "tokenizer" | "merges";

const stagger = {
  hidden: { opacity: 0, y: 10 },
  visible: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.35, ease: "easeOut" as const },
  },
};

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <span />
      <span />
      <span />
      <span />
    </div>
  );
}

function TopBar({ status }: { status: EngineStatus }) {
  const statusLabel = {
    idle: "Python engine not checked",
    waiting: "Waiting to tokenize",
    loading: "Connecting to Python engine",
    ready: "Python engine connected",
    error: "Python engine unavailable",
  }[status];

  return (
    <header className="topbar">
      <a className="brand" href="#workspace" aria-label="ByteForge home">
        <BrandMark />
        <span>byteforge</span>
        <span className="brand-divider" />
        <span className="brand-product">playground</span>
      </a>
      <div className="topbar-right">
        <div className={`engine-status engine-${status}`}>
          <span /> {statusLabel}
        </div>
        <a
          className="icon-link"
          href="https://github.com/jmokhtarx/byteforge"
          target="_blank"
          rel="noreferrer"
          aria-label="ByteForge on GitHub"
        >
          <Github size={17} strokeWidth={1.8} />
        </a>
        <button className="icon-link" aria-label="Help">
          <CircleHelp size={17} strokeWidth={1.8} />
        </button>
        <div className="avatar">JM</div>
      </div>
    </header>
  );
}

function Sidebar({
  activeView,
  onChangeView,
}: {
  activeView: PlaygroundView;
  onChangeView: (view: PlaygroundView) => void;
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-section-label">WORKSPACE</div>
      <button
        className={`side-nav${activeView === "tokenizer" ? " active" : ""}`}
        onClick={() => onChangeView("tokenizer")}
      >
        <Braces size={17} /> Tokenizer <span className="nav-dot" />
      </button>
      <button
        className={`side-nav${activeView === "merges" ? " active" : ""}`}
        onClick={() => onChangeView("merges")}
      >
        <Layers3 size={17} /> Merge explorer
        {activeView === "merges" && <span className="nav-dot" />}
      </button>
      <button className="side-nav" disabled>
        <Database size={17} /> Vocabulary <span className="soon">SOON</span>
      </button>
      <div className="sidebar-bottom">
        <div className="sidebar-version">
          <span className="version-dot" /> BYTEFORGE <span>v0.1.0</span>
        </div>
        <div className="sidebar-note">
          A byte-level BPE tokenizer, built from first principles.
        </div>
        <a
          href="https://github.com/jmokhtarx/byteforge"
          target="_blank"
          rel="noreferrer"
          className="repo-link"
        >
          View repository <ArrowUpRight size={14} />
        </a>
      </div>
    </aside>
  );
}

interface WorkspaceProps {
  text: string;
  status: EngineStatus;
  tokens: TokenDetail[] | null;
  selectedIndex: number | null;
  errorMessage: string;
  onTextChange: (text: string) => void;
  onSelectToken: (index: number) => void;
}

function Workspace({
  text,
  status,
  tokens,
  selectedIndex,
  errorMessage,
  onTextChange,
  onSelectToken,
}: WorkspaceProps) {
  const byteCount = useMemo(() => new TextEncoder().encode(text).length, [text]);
  const hasResult = status === "ready" && tokens !== null;
  const tokenCount = !text ? "0" : hasResult ? String(tokens.length) : "—";
  const ratio =
    hasResult && byteCount > 0 ? (tokens.length / byteCount).toFixed(3) : "—";

  return (
    <main className="workspace" id="workspace">
      <div className="breadcrumb">
        <span>Workspace</span>
        <span className="crumb-slash">/</span>
        <strong>Tokenizer</strong>
      </div>
      <motion.div
        className="page-heading"
        initial="hidden"
        animate="visible"
        variants={stagger}
      >
        <div>
          <div className="eyebrow">
            <Sparkles size={13} /> BYTE-LEVEL BPE
          </div>
          <h1>
            Tokenizer <span>playground</span>
          </h1>
          <p>See how your text becomes tokens, one merge at a time.</p>
        </div>
        <button className="model-select" disabled aria-label="Select model">
          <span className="model-icon">
            <Cpu size={16} />
          </span>
          <span className="model-label">
            <small>MODEL</small>
            <strong>ByteForge BPE</strong>
          </span>
          <ChevronDown size={15} className="model-chevron" />
        </button>
      </motion.div>

      <motion.section
        className="editor-card panel"
        initial="hidden"
        animate="visible"
        variants={stagger}
        transition={{ delay: 0.06 }}
      >
        <div className="panel-heading">
          <div className="panel-title">
            <span className="step-index">01</span>
            <div>
              <h2>Input text</h2>
              <p>Write or paste text to explore its tokenization.</p>
            </div>
          </div>
          <div className="editor-tools">
            <button className="text-tool" disabled>
              <ArrowDownToLine size={14} /> Load sample
            </button>
          </div>
        </div>
        <div className="editor-shell">
          <div className="line-number">1</div>
          <textarea
            aria-label="Input text"
            placeholder={
              "Start typing something interesting…\n\nTry English, العربية, or even a little ✨"
            }
            spellCheck={false}
            value={text}
            onChange={(event) => onTextChange(event.target.value)}
          />
          <div className="editor-language">TEXT</div>
        </div>
        <div className="editor-footer">
          <span>
            <span className="tiny-status" /> UTF-8
          </span>
          <span>
            {text.length} characters <i /> {byteCount} bytes
          </span>
        </div>
        <div className="action-row" aria-live="polite">
          <div className={`engine-hint hint-${status}`}>
            {status === "loading" || status === "waiting" ? (
              <LoaderCircle className="loading-icon" size={14} />
            ) : status === "ready" ? (
              <Check size={14} />
            ) : status === "error" ? (
              <XCircle size={14} />
            ) : (
              <WandSparkles size={14} />
            )}
            <span>
              {status === "idle" && "Results update automatically as you type"}
              {status === "waiting" && "Waiting for you to pause typing…"}
              {status === "loading" && "Tokenizing with the Python engine…"}
              {status === "ready" && "Updated from the Python ByteForge engine"}
              {status === "error" && "Could not reach the Python tokenizer API"}
            </span>
          </div>
        </div>
      </motion.section>

      <motion.section
        className="output-card panel"
        initial="hidden"
        animate="visible"
        variants={stagger}
        transition={{ delay: 0.12 }}
      >
        <div className="output-heading">
          <div className="panel-title">
            <span className="step-index">02</span>
            <div>
              <h2>Token stream</h2>
              <p>Each color represents a distinct token.</p>
            </div>
          </div>
          <div className="output-stats">
            <div>
              <strong>{tokenCount}</strong>
              <span>TOKENS</span>
            </div>
            <i />
            <div>
              <strong>{byteCount}</strong>
              <span>BYTES</span>
            </div>
            <i />
            <div>
              <strong>{ratio}</strong>
              <span>TOKENS / BYTE</span>
            </div>
          </div>
        </div>
        {status === "error" ? (
          <div className="stream-message stream-error" role="alert">
            <XCircle size={19} />
            <strong>Tokenization unavailable</strong>
            <span>{errorMessage}</span>
            <small>Keep editing; the next change will try the Python API again.</small>
          </div>
        ) : status === "loading" || status === "waiting" ? (
          <div className="stream-message" role="status">
            <LoaderCircle className="loading-icon" size={20} />
            <strong>{status === "waiting" ? "Updating shortly" : "Tokenizing text"}</strong>
            <span>
              {status === "waiting"
                ? "The Python engine will run when typing pauses."
                : "Waiting for the ByteForge response…"}
            </span>
          </div>
        ) : hasResult && tokens.length > 0 ? (
          <div className="token-stream" aria-label="Token stream">
            {tokens.map((token, index) => {
              const hue = (index * 137.508 + 82) % 360;
              return (
                <button
                  className={`token-chip${selectedIndex === index ? " selected" : ""}`}
                  key={`${index}-${token.token_id}`}
                  onClick={() => onSelectToken(index)}
                  aria-pressed={selectedIndex === index}
                  aria-label={`Token ID ${token.token_id}: ${token.display}`}
                  style={{ "--token-hue": `${hue}` } as CSSProperties}
                >
                  <span className="token-chip-text">{token.display}</span>
                  <span className="token-chip-id">{token.token_id}</span>
                </button>
              );
            })}
          </div>
        ) : (
          <div className="empty-stream">
            <div className="empty-art">
              <div className="orbit orbit-one" />
              <div className="orbit orbit-two" />
              <div className="empty-core">
                <Braces size={23} />
              </div>
              <span className="orbit-node node-one" />
              <span className="orbit-node node-two" />
              <span className="orbit-node node-three" />
            </div>
            <strong>
              {text ? "No tokens returned" : "Your tokens will appear here"}
            </strong>
            <span>
              {text
                ? "The Python engine returned an empty token sequence."
                : "Start typing above to send text to the Python engine."}
            </span>
          </div>
        )}
      </motion.section>

      <footer className="workspace-footer">
        <span>Built to make tokenization tangible.</span>
        <span>
          <span className="footer-light" /> Open source <i /> Python-powered
        </span>
      </footer>
    </main>
  );
}

function bytesToHex(bytes: number[]): string {
  return bytes.map((byte) => byte.toString(16).padStart(2, "0")).join(" ");
}

function Inspector({ token }: { token: TokenDetail | null }) {
  return (
    <aside className="inspector">
      <div className="inspector-tabs">
        <button className="inspector-tab selected">
          <span className="tab-indicator" /> Token details
        </button>
        <button className="inspector-tab">Analysis</button>
      </div>
      {token ? (
        <div className="token-inspector" aria-live="polite">
          <div className="detail-icon">
            <Layers3 size={18} />
          </div>
          <span className="detail-label">SELECTED TOKEN</span>
          <strong className="detail-token-display">{token.display || "(empty)"}</strong>
          <div className="detail-field">
            <span>Token ID</span>
            <code>{token.token_id}</code>
          </div>
          <div className="detail-field detail-byte-field">
            <span>Raw bytes <small>{token.raw_bytes.length} bytes</small></span>
            <code>{bytesToHex(token.raw_bytes) || "—"}</code>
          </div>
        </div>
      ) : (
        <div className="inspector-empty">
          <div className="detail-icon">
            <Layers3 size={18} />
          </div>
          <h3>Nothing selected</h3>
          <p>Choose a token in the stream to inspect its ID and exact bytes.</p>
        </div>
      )}
      <div className="inspector-divider" />
      <div className="inspector-section">
        <div className="inspector-section-heading">
          <span>QUICK REFERENCE</span>
          <ChevronDown size={14} />
        </div>
        <div className="reference-row">
          <span>Base vocabulary</span>
          <strong>256 bytes</strong>
        </div>
        <div className="reference-row">
          <span>Merge IDs start at</span>
          <strong>256</strong>
        </div>
        <div className="reference-row">
          <span>Text encoding</span>
          <strong>UTF-8</strong>
        </div>
      </div>
      <div className="inspector-tip">
        <div className="tip-icon">
          <Sparkles size={14} />
        </div>
        <div>
          <strong>Byte-level, by design</strong>
          <p>
            Tokens can split across character boundaries. ByteForge keeps every
            byte intact.
          </p>
        </div>
      </div>
      <div className="inspector-bottom">
        <span>NEED A HAND?</span>
        <a
          href="https://github.com/jmokhtarx/byteforge#readme"
          target="_blank"
          rel="noreferrer"
        >
          Read the docs <ArrowUpRight size={13} />
        </a>
      </div>
    </aside>
  );
}

export default function App() {
  const [activeView, setActiveView] = useState<PlaygroundView>("tokenizer");
  const [text, setText] = useState("");
  const [status, setStatus] = useState<EngineStatus>("idle");
  const [tokens, setTokens] = useState<TokenDetail[] | null>(null);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState("");
  const requestSequence = useRef(0);
  const activeRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!text) return;

    const sequence = requestSequence.current;
    const controller = new AbortController();
    activeRequest.current = controller;
    const timeout = window.setTimeout(() => {
      if (sequence !== requestSequence.current) return;
      setStatus("loading");
      void tokenizeText(text, controller.signal)
        .then(({ tokens: nextTokens }) => {
          if (sequence !== requestSequence.current) return;
          setTokens(nextTokens);
          setSelectedIndex(nextTokens.length > 0 ? 0 : null);
          setErrorMessage("");
          setStatus("ready");
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted || sequence !== requestSequence.current) {
            return;
          }
          setTokens(null);
          setSelectedIndex(null);
          setErrorMessage(
            error instanceof Error ? error.message : "Unexpected tokenizer API error.",
          );
          setStatus("error");
        });
    }, 200);

    return () => {
      window.clearTimeout(timeout);
      controller.abort();
      if (activeRequest.current === controller) activeRequest.current = null;
    };
  }, [text]);

  function handleTextChange(nextText: string) {
    requestSequence.current += 1;
    activeRequest.current?.abort();
    activeRequest.current = null;
    setText(nextText);
    setTokens(null);
    setSelectedIndex(null);
    setErrorMessage("");
    setStatus(nextText ? "waiting" : "idle");
  }

  const selectedToken =
    selectedIndex !== null && tokens ? (tokens[selectedIndex] ?? null) : null;

  return (
    <div className="app-shell">
      <TopBar status={status} />
      <div className="app-body">
        <Sidebar activeView={activeView} onChangeView={setActiveView} />
        {activeView === "tokenizer" ? (
          <>
            <Workspace
              text={text}
              status={status}
              tokens={tokens}
              selectedIndex={selectedIndex}
              errorMessage={errorMessage}
              onTextChange={handleTextChange}
              onSelectToken={setSelectedIndex}
            />
            <Inspector token={selectedToken} />
          </>
        ) : (
          <MergeExplorer onEngineStatusChange={setStatus} />
        )}
      </div>
    </div>
  );
}
