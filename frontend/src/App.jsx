import React, { useState, useEffect, useRef } from 'react';
import {
  Send,
  Sparkles,
  Bot,
  User,
  Clock,
  ExternalLink,
  RotateCcw,
  BookOpen,
  HelpCircle,
  Check,
  Copy,
  GraduationCap,
  AlertCircle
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
    name: "v4 Agentic RAG",
    tag: "LangGraph StateGraph",
    tagClass: "tag-v4",
    description: "Multi-step agent: query classification & rewrite, score threshold grading, reformulation retry, and fallback."
  },
  v3: {
    name: "v3 Grounded RAG",
    tag: "Strict Anti-Hallucination",
    tagClass: "tag-v3",
    description: "Official college assistant. Answers strictly from retrieved chunks, refuses ungrounded queries, cites URL sources."
  },
  v2: {
    name: "v2 Few-Shot RAG",
    tag: "Context + 3 Examples",
    tagClass: "tag-v2",
    description: "Retrieves top 4 chunks and uses in-context learning demonstrations (fees, eligibility, dates) to guide extraction."
  },
  v1: {
    name: "v1 Zero-Shot",
    tag: "Baseline LLM (No Context)",
    tagClass: "tag-v1",
    description: "Plain LLM answering purely from internal weights without RAG retrieval. Demonstrates hallucination tendencies."
  }
};

export default function App() {
  const [messages, setMessages] = useState([]);
  const [inputQuery, setInputQuery] = useState('');
  const [selectedVersion, setSelectedVersion] = useState('v4');
  const [isLoading, setIsLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [errorBanner, setErrorBanner] = useState('');

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  // Check backend health on mount and periodically
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
        if (res.ok) {
          setBackendOnline(true);
        } else {
          setBackendOnline(false);
        }
      } catch (err) {
        setBackendOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  // Auto-scroll to bottom of messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleSend = async (queryToSend) => {
    const query = (queryToSend || inputQuery).trim();
    if (!query || isLoading) return;

    setErrorBanner('');
    setInputQuery('');

    // Add user message to UI
    const userMsgId = Date.now().toString();
    const userMsg = {
      id: userMsgId,
      sender: 'user',
      text: query,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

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
        throw new Error(errData.detail || `Server responded with HTTP ${response.status}`);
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
      console.error('Chat API Error:', err);
      setErrorBanner(`Failed to contact chatbot backend: ${err.message}. Ensure backend is running on ${API_BASE_URL}`);
      const errorBotMsg = {
        id: (Date.now() + 1).toString(),
        sender: 'bot',
        text: `⚠️ Error: Could not get answer from backend (${err.message}).\n\nPlease ensure the FastAPI server is running with: python -m uvicorn backend.main:app --reload`,
        sources: [],
        latency: 0,
        version: selectedVersion,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      setMessages((prev) => [...prev, errorBotMsg]);
    } finally {
      setIsLoading(false);
      setTimeout(() => inputRef.current?.focus(), 100);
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
  };

  const activeVersionMeta = VERSION_DETAILS[selectedVersion] || VERSION_DETAILS.v3;

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="brand-section">
          <div className="brand-icon-wrapper">
            <GraduationCap size={24} />
          </div>
          <div>
            <h1 className="brand-title">GIFT Autonomous RAG Assistant</h1>
            <div className="brand-subtitle">
              <span className={`status-dot ${backendOnline ? '' : 'offline'}`} />
              <span>{backendOnline ? 'API Connected (FastAPI)' : 'Backend Offline'}</span>
              <span>•</span>
              <span>ChromaDB Vector Store</span>
            </div>
          </div>
        </div>

        <div className="header-controls">
          <div className="version-control-group">
            <label className="version-label" htmlFor="version-select">
              Prompt Engineering Strategy
            </label>
            <select
              id="version-select"
              className="version-select"
              value={selectedVersion}
              onChange={(e) => setSelectedVersion(e.target.value)}
            >
              <option value="v4">v4 Agentic RAG (LangGraph)</option>
              <option value="v3">v3 Grounded RAG (Strict Guardrails)</option>
              <option value="v2">v2 Few-Shot RAG (Context + 3 Examples)</option>
              <option value="v1">v1 Zero-Shot (No Context Baseline)</option>
            </select>
          </div>
        </div>
      </header>

      {/* Main Chat Area */}
      <div className="chat-main-wrapper">
        <div className="chat-card">
          {/* Version Banner */}
          <div className="version-banner">
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className={`version-tag ${activeVersionMeta.tagClass}`}>
                {activeVersionMeta.tag}
              </span>
              <span>{activeVersionMeta.description}</span>
            </div>
            {messages.length > 0 && (
              <button className="clear-btn" onClick={clearChat} title="Reset chat history">
                Clear Chat
              </button>
            )}
          </div>

          {/* Messages Container */}
          <div className="messages-container">
            {errorBanner && (
              <div style={{
                padding: '10px 14px',
                borderRadius: '8px',
                background: 'rgba(244, 63, 94, 0.15)',
                border: '1px solid rgba(244, 63, 94, 0.3)',
                color: '#fda4af',
                fontSize: '0.85rem',
                display: 'flex',
                alignItems: 'center',
                gap: '8px'
              }}>
                <AlertCircle size={16} />
                <span>{errorBanner}</span>
              </div>
            )}

            {messages.length === 0 ? (
              <div className="welcome-screen">
                <div className="welcome-badge">
                  <Sparkles size={14} />
                  <span>Prompt Engineering & RAG Architecture</span>
                </div>
                <h2 className="welcome-title">Ask anything about GIFT Autonomous, Bhubaneswar</h2>
                <p className="welcome-desc">
                  This system combines <strong>vector semantic search</strong> over college documents with
                  custom <strong>prompt engineering guardrails</strong> to answer queries accurately without hallucination.
                </p>

                <div className="quick-questions-grid">
                  {SUGGESTED_QUESTIONS.map((question, idx) => (
                    <button
                      key={idx}
                      className="quick-question-btn"
                      onClick={() => handleSend(question)}
                    >
                      <HelpCircle size={16} className="quick-btn-icon" />
                      <span>{question}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div key={msg.id} className={`message-row ${msg.sender}`}>
                  {msg.sender === 'bot' && (
                    <div className="message-avatar bot">
                      <Bot size={18} />
                    </div>
                  )}

                  <div className="message-content-wrapper">
                    <div className={`bubble ${msg.sender}`}>
                      {msg.text.split('\n\n').map((paragraph, pIdx) => (
                        <p key={pIdx}>
                          {paragraph.split('\n').map((line, lIdx) => (
                            <React.Fragment key={lIdx}>
                              {line}
                              {lIdx < paragraph.split('\n').length - 1 && <br />}
                            </React.Fragment>
                          ))}
                        </p>
                      ))}

                      {/* Sources Section for Bot Answers */}
                      {msg.sender === 'bot' && msg.sources && msg.sources.length > 0 && (
                        <div className="sources-card">
                          <div className="sources-header">
                            <BookOpen size={13} />
                            <span>Retrieved College Sources ({msg.sources.length})</span>
                          </div>
                          {msg.sources.map((src, sIdx) => (
                            <div key={sIdx} className="source-item">
                              <a
                                href={src.source}
                                target="_blank"
                                rel="noreferrer"
                                className="source-link"
                                title={src.source}
                              >
                                <ExternalLink size={12} />
                                <span>{src.title || src.source}</span>
                              </a>
                              {typeof src.score === 'number' && (
                                <span className="source-score-badge">
                                  {Math.round(src.score * 100)}% match
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Metadata & Actions */}
                    <div className="message-meta-bar">
                      <span>{msg.timestamp}</span>
                      {msg.sender === 'bot' && (
                        <>
                          {typeof msg.latency === 'number' && (
                            <span className="meta-latency">
                              <Clock size={11} />
                              {msg.latency}s
                            </span>
                          )}
                          <span className={`version-tag ${VERSION_DETAILS[msg.version]?.tagClass || 'tag-v3'}`}>
                            {msg.version?.toUpperCase() || 'V3'}
                          </span>
                          <button
                            className="copy-btn"
                            onClick={() => copyToClipboard(msg.text, msg.id)}
                            title="Copy to clipboard"
                          >
                            {copiedId === msg.id ? <Check size={12} /> : <Copy size={12} />}
                            <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                          </button>
                        </>
                      )}
                    </div>
                  </div>

                  {msg.sender === 'user' && (
                    <div className="message-avatar user">
                      <User size={18} />
                    </div>
                  )}
                </div>
              ))
            )}

            {/* Typing Indicator */}
            {isLoading && (
              <div className="message-row">
                <div className="message-avatar bot">
                  <Bot size={18} />
                </div>
                <div className="message-content-wrapper">
                  <div className="typing-bubble">
                    <div className="typing-dot" />
                    <div className="typing-dot" />
                    <div className="typing-dot" />
                  </div>
                  <div className="message-meta-bar">
                    <span>Searching college vector index & generating response...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {/* Chat Input */}
          <div className="chat-input-wrapper">
            <form
              className="input-form"
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
            >
              <input
                ref={inputRef}
                type="text"
                className="chat-input"
                placeholder="Ask about admissions, fee structures, eligibility cutoffs, dates, hostels..."
                value={inputQuery}
                onChange={(e) => setInputQuery(e.target.value)}
                disabled={isLoading}
                id="chat-query-input"
              />
              <button
                type="submit"
                className="send-btn"
                disabled={isLoading || !inputQuery.trim()}
                id="send-query-btn"
                aria-label="Send query"
              >
                <Send size={18} />
              </button>
            </form>

            <div className="input-footer">
              <span>
                Prompt Version: <strong>{activeVersionMeta.name}</strong> • Retrieval: <strong>all-MiniLM-L6-v2 + ChromaDB</strong>
              </span>
              <span>FastAPI Backend: http://127.0.0.1:8000</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
