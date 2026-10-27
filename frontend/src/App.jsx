import React, { useState, useEffect, useRef } from 'react';
import {
  motion,
  AnimatePresence,
  useReducedMotion
} from 'framer-motion';
import {
  Send,
  Loader2,
  ExternalLink,
  Check,
  Copy,
  ArrowRight,
  RotateCcw,
  AlertCircle,
  Sun,
  Moon,
  ChevronDown
} from 'lucide-react';

const API_BASE_URL = 'http://127.0.0.1:8000';

const SUGGESTED_QUESTIONS = [
  "What is the annual tuition fee for B.Tech CSE at GIFT?",
  "What are the hostel fees and caution money per semester?",
  "What are the eligibility guidelines for working professionals at GIFT?",
  "What scholarship percentage is offered to ladies by Balaram Panda Trust?",
  "What salary package was offered by Federal Bank during campus placement?",
  "What is the NAAC accreditation grade of GIFT Autonomous?"
];

const VERSION_DETAILS = {
  v4: {
    code: "v4",
    name: "Agentic RAG",
    tagline: "LangGraph StateGraph",
    description: "Self-correcting multi-step agent: intent classification, query reformulation, score-threshold document grading, and fallback routing."
  },
  v3: {
    code: "v3",
    name: "Grounded RAG",
    tagline: "Strict Negative Constraints",
    description: "Production grounded assistant. Strict negative constraints answer purely from retrieved context and refuse ungrounded queries."
  },
  v2: {
    code: "v2",
    name: "Few-Shot RAG",
    tagline: "Context + Demonstrations",
    description: "Retrieves top 4 vector chunks and applies in-context learning demonstration pairs to extract exact figures."
  },
  v1: {
    code: "v1",
    name: "Zero-Shot",
    tagline: "Parametric Baseline",
    description: "Baseline LLM answering directly from internal weights without vector retrieval, demonstrating hallucination tendencies."
  }
};

const getInitialTheme = () => {
  try {
    const saved = localStorage.getItem('gift-rag-theme');
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // Fallback if localStorage is inaccessible
  }
  if (typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
};

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [messages, setMessages] = useState([]);
  const [inputQuery, setInputQuery] = useState('');
  const [selectedVersion, setSelectedVersion] = useState('v4');
  const [isVersionMenuOpen, setIsVersionMenuOpen] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isSlowLoading, setIsSlowLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [errorBanner, setErrorBanner] = useState('');

  const shouldReduceMotion = useReducedMotion();
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);
  const slowTimerRef = useRef(null);
  const versionSelectorRef = useRef(null);

  // Synchronize theme changes to document and localStorage
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('gift-rag-theme', theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  // Close version menu on outside click or escape key
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (versionSelectorRef.current && !versionSelectorRef.current.contains(e.target)) {
        setIsVersionMenuOpen(false);
      }
    };
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') setIsVersionMenuOpen(false);
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  // Backend readiness health check
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
        setBackendOnline(res.ok);
      } catch {
        setBackendOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  // Auto-scroll on new messages or loading transitions
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: shouldReduceMotion ? 'auto' : 'smooth' });
  }, [messages, isLoading, isSlowLoading, shouldReduceMotion]);

  // Dynamic textarea auto-height
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  }, [inputQuery]);

  const handleSend = async (queryToSend) => {
    const query = (queryToSend || inputQuery).trim();
    if (!query || isLoading) return;

    setErrorBanner('');
    setInputQuery('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }

    const userMsg = {
      id: Date.now().toString(),
      sender: 'user',
      text: query,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);
    setIsSlowLoading(false);

    // Rate-limit fallback message timer (if request exceeds 8 seconds)
    slowTimerRef.current = setTimeout(() => {
      setIsSlowLoading(true);
    }, 8000);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: query,
          version: selectedVersion,
        }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error (${response.status})`);
      }

      const data = await response.json();

      const botMsg = {
        id: (Date.now() + 1).toString(),
        sender: 'bot',
        text: data.answer,
        sources: data.sources || [],
        latency: data.latency,
        version: data.version || selectedVersion,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      console.error('Chat error:', err);
      setErrorBanner(err.message || 'Unable to connect to the backend.');
      const errorBotMsg = {
        id: (Date.now() + 1).toString(),
        sender: 'bot',
        text: `Error: Unable to retrieve answer (${err.message}). Please ensure the backend server is running on http://127.0.0.1:8000.`,
        sources: [],
        latency: 0,
        version: selectedVersion,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      setMessages((prev) => [...prev, errorBotMsg]);
    } finally {
      clearTimeout(slowTimerRef.current);
      setIsLoading(false);
      setIsSlowLoading(false);
      setTimeout(() => textareaRef.current?.focus(), 50);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const copyToClipboard = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const clearChat = () => {
    setMessages([]);
    setErrorBanner('');
    setTimeout(() => textareaRef.current?.focus(), 50);
  };

  const activeVersion = VERSION_DETAILS[selectedVersion] || VERSION_DETAILS.v4;

  return (
    <div className="editorial-app">
      {/* Top Masthead Header */}
      <header className="masthead">
        <div className="masthead-inner">
          <div className="brand-group">
            <span className="brand-eyebrow">Institutional Intelligence</span>
            <div className="brand-row">
              <h1 className="brand-title">GIFT Autonomous</h1>
              <span
                className={`status-pill ${backendOnline ? 'online' : 'offline'}`}
                aria-label={backendOnline ? "Backend Connected" : "Backend Disconnected"}
              >
                <span className="status-indicator" />
                <span className="status-label">{backendOnline ? "Online" : "Offline"}</span>
              </span>
            </div>
          </div>

          <div className="controls-group">
            {/* Custom Animated Version Dropdown */}
            <div className="version-selector-wrapper" ref={versionSelectorRef}>
              <button
                type="button"
                className="version-trigger-btn"
                onClick={() => setIsVersionMenuOpen((prev) => !prev)}
                aria-expanded={isVersionMenuOpen}
                aria-haspopup="listbox"
                aria-label={`Current strategy: ${activeVersion.name}. Click to change strategy.`}
              >
                <span className="version-trigger-code">{activeVersion.code}</span>
                <span className="version-trigger-label">{activeVersion.name}</span>
                <ChevronDown
                  size={14}
                  className={`version-chevron ${isVersionMenuOpen ? 'open' : ''}`}
                />
              </button>

              <AnimatePresence>
                {isVersionMenuOpen && (
                  <motion.div
                    className="version-menu"
                    role="listbox"
                    aria-label="Select RAG Strategy"
                    initial={{
                      opacity: 0,
                      y: shouldReduceMotion ? 0 : -8,
                      scale: shouldReduceMotion ? 1 : 0.96
                    }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    exit={{
                      opacity: 0,
                      y: shouldReduceMotion ? 0 : -8,
                      scale: shouldReduceMotion ? 1 : 0.96
                    }}
                    transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
                  >
                    {Object.values(VERSION_DETAILS).map((ver) => {
                      const isSelected = ver.code === selectedVersion;
                      return (
                        <button
                          key={ver.code}
                          type="button"
                          role="option"
                          aria-selected={isSelected}
                          className={`version-option ${isSelected ? 'selected' : ''}`}
                          onClick={() => {
                            setSelectedVersion(ver.code);
                            setIsVersionMenuOpen(false);
                          }}
                        >
                          {isSelected && (
                            <motion.div
                              layoutId="version-highlight"
                              className="version-active-bg"
                              transition={{ type: 'spring', stiffness: 500, damping: 35 }}
                            />
                          )}
                          <div className="version-option-header">
                            <span className="version-option-title">
                              <span className="version-option-code">{ver.code}</span>
                              <span>{ver.name}</span>
                            </span>
                            {isSelected && <Check size={13} color="var(--accent)" />}
                          </div>
                          <span className="version-option-desc">{ver.tagline}</span>
                        </button>
                      );
                    })}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {/* Clear Chat Button */}
            {messages.length > 0 && (
              <button
                type="button"
                className="clear-button"
                onClick={clearChat}
                title="Reset conversation"
                aria-label="Reset conversation"
              >
                <RotateCcw size={13} />
                <span>Reset</span>
              </button>
            )}

            {/* Theme Toggle (Sun/Moon with Animated Swap) */}
            <button
              type="button"
              className="theme-toggle-btn"
              onClick={toggleTheme}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            >
              <AnimatePresence mode="wait" initial={false}>
                {theme === 'dark' ? (
                  <motion.div
                    key="sun"
                    initial={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : -90,
                      scale: shouldReduceMotion ? 1 : 0.75
                    }}
                    animate={{ opacity: 1, rotate: 0, scale: 1 }}
                    exit={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : 90,
                      scale: shouldReduceMotion ? 1 : 0.75
                    }}
                    transition={{ duration: 0.2 }}
                  >
                    <Sun size={15} />
                  </motion.div>
                ) : (
                  <motion.div
                    key="moon"
                    initial={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : 90,
                      scale: shouldReduceMotion ? 1 : 0.75
                    }}
                    animate={{ opacity: 1, rotate: 0, scale: 1 }}
                    exit={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : -90,
                      scale: shouldReduceMotion ? 1 : 0.75
                    }}
                    transition={{ duration: 0.2 }}
                  >
                    <Moon size={15} />
                  </motion.div>
                )}
              </AnimatePresence>
            </button>
          </div>
        </div>

        {/* Strategy Context Ribbon */}
        <div className="strategy-ribbon">
          <div className="strategy-ribbon-inner">
            <span className="strategy-code">{activeVersion.code}</span>
            <span className="strategy-divider">/</span>
            <span className="strategy-name">{activeVersion.name}</span>
            <span className="strategy-description">— {activeVersion.description}</span>
          </div>
        </div>
      </header>

      {/* Main Reading / Conversation Stage */}
      <main className="conversation-stage">
        <div className="conversation-container">
          {errorBanner && (
            <motion.div
              className="error-banner"
              role="alert"
              initial={{ opacity: 0, y: shouldReduceMotion ? 0 : -6 }}
              animate={{ opacity: 1, y: 0 }}
            >
              <AlertCircle size={15} />
              <span>{errorBanner}</span>
            </motion.div>
          )}

          {messages.length === 0 ? (
            /* Empty State Hero & Framer-Motion Staggered Starters */
            <section className="empty-state">
              <motion.div
                className="empty-state-header"
                initial={{ opacity: 0, y: shouldReduceMotion ? 0 : 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
              >
                <span className="section-label">Institutional Knowledge Base</span>
                <h2 className="empty-state-title">Ask anything about GIFT.</h2>
                <p className="empty-state-sub">
                  Administrative facts on admissions, tuition fees, eligibility, hostel policies, and placements.
                </p>
              </motion.div>

              <div className="starter-inquiries-block">
                <span className="starter-label">Recommended Inquiries</span>
                <motion.div
                  className="starter-grid"
                  initial="hidden"
                  animate="show"
                  variants={{
                    hidden: { opacity: 0 },
                    show: {
                      opacity: 1,
                      transition: {
                        staggerChildren: shouldReduceMotion ? 0 : 0.06,
                      },
                    },
                  }}
                >
                  {SUGGESTED_QUESTIONS.map((question, idx) => (
                    <motion.button
                      key={idx}
                      type="button"
                      className="starter-row"
                      onClick={() => handleSend(question)}
                      variants={{
                        hidden: { opacity: 0, y: shouldReduceMotion ? 0 : 10 },
                        show: { opacity: 1, y: 0 },
                      }}
                      whileHover={
                        shouldReduceMotion
                          ? {}
                          : { y: -2, borderColor: 'var(--accent)' }
                      }
                      whileTap={shouldReduceMotion ? {} : { scale: 0.98 }}
                      transition={{ duration: 0.2 }}
                    >
                      <span className="starter-query-text">{question}</span>
                      <ArrowRight size={13} className="starter-arrow" />
                    </motion.button>
                  ))}
                </motion.div>
              </div>
            </section>
          ) : (
            /* Messages Stream with Framer-Motion Layout and AnimatePresence */
            <div className="messages-stream">
              <AnimatePresence initial={false}>
                {messages.map((msg) => (
                  <motion.article
                    key={msg.id}
                    layout={!shouldReduceMotion}
                    initial={{
                      opacity: 0,
                      y: shouldReduceMotion ? 0 : 12,
                    }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{
                      type: 'spring',
                      stiffness: 350,
                      damping: 28,
                    }}
                    className={`message-entry ${msg.sender}`}
                    aria-label={`${msg.sender === 'user' ? 'User query' : 'Assistant response'}`}
                  >
                    {msg.sender === 'user' ? (
                      <div className="user-bubble-wrapper">
                        <div className="user-bubble">
                          <p className="user-text">{msg.text}</p>
                        </div>
                        <div className="entry-meta user-meta">
                          <time>{msg.timestamp}</time>
                        </div>
                      </div>
                    ) : (
                      <div className="editorial-entry">
                        {/* Bot Editorial Answer with Soft Fade */}
                        <motion.div
                          className="editorial-body"
                          initial={{ opacity: 0 }}
                          animate={{ opacity: 1 }}
                          transition={{ duration: 0.3 }}
                        >
                          {msg.text.split('\n\n').map((paragraph, pIdx) => (
                            <p key={pIdx} className="editorial-paragraph">
                              {paragraph.split('\n').map((line, lIdx) => (
                                <React.Fragment key={lIdx}>
                                  {line}
                                  {lIdx < paragraph.split('\n').length - 1 && <br />}
                                </React.Fragment>
                              ))}
                            </p>
                          ))}
                        </motion.div>

                        {/* Staggered Sources Pill Links */}
                        {msg.sources && msg.sources.length > 0 && (
                          <div className="sources-container">
                            <span className="sources-heading">Sources</span>
                            <motion.div
                              className="sources-pill-row"
                              initial="hidden"
                              animate="show"
                              variants={{
                                hidden: { opacity: 0 },
                                show: {
                                  opacity: 1,
                                  transition: {
                                    staggerChildren: shouldReduceMotion ? 0 : 0.05,
                                  },
                                },
                              }}
                            >
                              {msg.sources.map((src, sIdx) => (
                                <motion.a
                                  key={sIdx}
                                  href={src.source}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="source-pill"
                                  title={src.source}
                                  variants={{
                                    hidden: { opacity: 0, scale: 0.95 },
                                    show: { opacity: 1, scale: 1 },
                                  }}
                                  whileHover={
                                    shouldReduceMotion
                                      ? {}
                                      : { y: -2, borderColor: 'var(--accent)' }
                                  }
                                >
                                  <span className="source-title">{src.title || src.source}</span>
                                  {typeof src.score === 'number' && (
                                    <span className="source-score">
                                      {Math.round(src.score * 100)}%
                                    </span>
                                  )}
                                  <ExternalLink size={10} className="source-icon" />
                                </motion.a>
                              ))}
                            </motion.div>
                          </div>
                        )}

                        {/* Metadata Footer */}
                        <footer className="editorial-footer">
                          <div className="footer-meta-left">
                            <time>{msg.timestamp}</time>
                            {typeof msg.latency === 'number' && (
                              <>
                                <span className="meta-dot">•</span>
                                <span className="meta-latency">{msg.latency}s</span>
                              </>
                            )}
                            <span className="meta-dot">•</span>
                            <span className="meta-version">{msg.version?.toUpperCase() || 'V4'}</span>
                          </div>

                          <button
                            type="button"
                            className="copy-action-btn"
                            onClick={() => copyToClipboard(msg.text, msg.id)}
                            title="Copy response to clipboard"
                            aria-label="Copy response"
                          >
                            {copiedId === msg.id ? (
                              <>
                                <Check size={11} className="copy-icon-success" />
                                <span>Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy size={11} />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        </footer>
                      </div>
                    )}
                  </motion.article>
                ))}
              </AnimatePresence>

              {/* Framer-Motion Animated Typing Indicator */}
              {isLoading && (
                <motion.div
                  className="editorial-entry loading-entry"
                  initial={{ opacity: 0, y: shouldReduceMotion ? 0 : 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                >
                  <div className="typing-indicator" aria-label="Assistant is thinking">
                    {[0, 1, 2].map((i) => (
                      <motion.span
                        key={i}
                        className="typing-pulse"
                        animate={
                          shouldReduceMotion
                            ? {}
                            : {
                                scale: [0.75, 1.25, 0.75],
                                opacity: [0.35, 1, 0.35],
                              }
                        }
                        transition={{
                          duration: 1.2,
                          repeat: Infinity,
                          ease: "easeInOut",
                          delay: i * 0.18,
                        }}
                      />
                    ))}
                  </div>

                  {isSlowLoading && (
                    <motion.p
                      className="slow-notice"
                      role="status"
                      initial={{ opacity: 0, y: shouldReduceMotion ? 0 : 4 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.3 }}
                    >
                      Still working, the free API tier is rate limited.
                    </motion.p>
                  )}
                </motion.div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>
      </main>

      {/* Pinned Bottom Input Bar */}
      <footer className="input-dock">
        <div className="input-dock-inner">
          <form
            className="input-bar"
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
          >
            <textarea
              ref={textareaRef}
              rows={1}
              className="chat-textarea"
              placeholder="Ask about admissions, fees, cutoffs, hostels, scholarships..."
              value={inputQuery}
              onChange={(e) => setInputQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              aria-label="Your college inquiry"
              id="college-query-textarea"
            />

            {/* Circular Accent Send Button with Loading Morph */}
            <motion.button
              type="submit"
              className="submit-circle-btn"
              disabled={isLoading || !inputQuery.trim()}
              aria-label="Send message"
              title="Send (Enter)"
              whileHover={
                shouldReduceMotion || isLoading || !inputQuery.trim()
                  ? {}
                  : { scale: 1.05 }
              }
              whileTap={
                shouldReduceMotion || isLoading || !inputQuery.trim()
                  ? {}
                  : { scale: 0.92 }
              }
            >
              <AnimatePresence mode="wait" initial={false}>
                {isLoading ? (
                  <motion.div
                    key="spinner"
                    initial={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : -90,
                      scale: shouldReduceMotion ? 1 : 0.7,
                    }}
                    animate={{ opacity: 1, rotate: 0, scale: 1 }}
                    exit={{
                      opacity: 0,
                      rotate: shouldReduceMotion ? 0 : 90,
                      scale: shouldReduceMotion ? 1 : 0.7,
                    }}
                    transition={{ duration: 0.18 }}
                  >
                    <Loader2 size={15} className="send-spinner" />
                  </motion.div>
                ) : (
                  <motion.div
                    key="send"
                    initial={{ opacity: 0, scale: shouldReduceMotion ? 1 : 0.7 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: shouldReduceMotion ? 1 : 0.7 }}
                    transition={{ duration: 0.18 }}
                  >
                    <Send size={15} />
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.button>
          </form>

          <div className="input-caption">
            <span>Official College Knowledge Base</span>
            <span className="caption-divider">•</span>
            <span>Enter to send, Shift + Enter for new line</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
