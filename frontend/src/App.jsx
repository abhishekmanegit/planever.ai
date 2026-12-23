import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getHealth, sendChat } from "./api";
import { copyText } from "./clipboard";
import BrandMark from "./components/BrandMark";
import HomePage from "./components/HomePage";
import SplashScreen from "./components/SplashScreen";
import MarkdownMessage from "./components/MarkdownMessage";
import TripPlanner from "./components/TripPlanner";
import {
  AlertIcon,
  ArrowsLeftRightIcon,
  CheckIcon,
  ChevronRightIcon,
  CloseIcon,
  CopyIcon,
  GhostIcon,
  HomeIcon,
  MoonIcon,
  PencilIcon,
  PlusIcon,
  SendIcon,
  ShieldCheckIcon,
  SidebarIcon,
  SparkIcon,
  StopIcon,
  SunIcon,
  TrashIcon,
  WalkIcon,
} from "./components/Icons";

const THEME_KEY = "abhiai-theme";
const CHATS_KEY = "abhiai-chats-v1";
const ACTIVE_CHAT_KEY = "abhiai-active-chat-v1";
const SIDEBAR_COLLAPSED_KEY = "abhiai-sidebar-collapsed-v1";
const GHOST_CHAT_ID = "ghost";

const SUGGESTIONS = [
  "What is polymorphism in Java?",
  "Explain database indexing.",
  "How does breadth-first search work?",
  "What causes a deadlock in operating systems?",
];

const WELCOME_LINES = [
  "What would you like to work on?",
  "Ask a question to get started.",
  "What can I help you learn today?",
  "Where would you like to start?",
  "Choose a topic or ask your own question.",
  "What are you studying today?",
];

const GENERATION = {
  temperature: 0.4,
  topK: 40,
  topP: 0.9,
  maxNewTokens: 120,
  repetitionPenalty: 1.2,
};

function pickWelcomeLine() {
  return WELCOME_LINES[Math.floor(Math.random() * WELCOME_LINES.length)];
}

function makeId() {
  return crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
}

function safeGetItem(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetItem(key, value) {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

function preferredTheme() {
  const stored = safeGetItem(THEME_KEY);
  if (stored === "light" || stored === "dark") return stored;
  return "dark";
}

function makeChat(title = "New chat") {
  const now = Date.now();
  return {
    id: makeId(),
    title,
    messages: [],
    sessionId: makeId(),
    createdAt: now,
    updatedAt: now,
  };
}

function makeGhostChat() {
  const now = Date.now();
  return {
    id: GHOST_CHAT_ID,
    title: "Ghost Chat",
    messages: [],
    sessionId: makeId(),
    isGhost: true,
    createdAt: now,
    updatedAt: now,
  };
}

function loadChats() {
  try {
    const raw = safeGetItem(CHATS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [makeChat()];

    const chats = parsed
      .filter((chat) => chat && typeof chat === "object")
      .map((chat) => ({
        id: typeof chat.id === "string" ? chat.id : makeId(),
        title: typeof chat.title === "string" && chat.title ? chat.title : "New chat",
        messages: Array.isArray(chat.messages) ? chat.messages : [],
        sessionId: typeof chat.sessionId === "string" ? chat.sessionId : makeId(),
        createdAt: Number(chat.createdAt) || Date.now(),
        updatedAt: Number(chat.updatedAt) || Date.now(),
      }));

    return chats.length ? chats : [makeChat()];
  } catch {
    return [makeChat()];
  }
}

function initialState() {
  const chats = loadChats();
  const stored = safeGetItem(ACTIVE_CHAT_KEY);
  const activeId = chats.some((chat) => chat.id === stored) ? stored : chats[0].id;
  return { chats, activeId };
}

function parseLocation() {
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  if (hash === "planner" || hash === "chat") {
    return { screen: "workspace", view: hash };
  }
  if (!hash) {
    return { screen: "home", view: null };
  }
  return null;
}

function serializeChat(chat) {
  return {
    ...chat,
    messages: chat.messages.map((message) => ({
      id: message.id,
      role: message.role,
      content: message.content,
      meta: message.meta?.intent ? { intent: message.meta.intent } : undefined,
    })),
  };
}

function titleFromMessage(text) {
  const flat = text.replace(/\s+/g, " ").trim();
  if (!flat) return "New chat";
  return flat.length > 42 ? `${flat.slice(0, 41)}…` : flat;
}

function groupChats(chats) {
  const sorted = [...chats].sort((a, b) => b.updatedAt - a.updatedAt);
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const yesterday = today - 86400000;
  const week = today - 7 * 86400000;
  const groups = new Map();

  for (const chat of sorted) {
    let label = "Older";
    if (chat.updatedAt >= today) label = "Today";
    else if (chat.updatedAt >= yesterday) label = "Yesterday";
    else if (chat.updatedAt >= week) label = "Previous 7 days";
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(chat);
  }

  return [...groups.entries()].map(([label, items]) => ({ label, chats: items }));
}

export default function App() {
  const initial = useRef(null);
  if (!initial.current) initial.current = initialState();
  const initialNav = useRef(null);
  if (!initialNav.current) {
    initialNav.current = parseLocation() || { screen: "home", view: null };
  }

  const [chats, setChats] = useState(initial.current.chats);
  const [activeChatId, setActiveChatId] = useState(initial.current.activeId);
  const [ghostChat, setGhostChat] = useState(makeGhostChat);
  const [input, setInput] = useState("");
  const [loadingChatId, setLoadingChatId] = useState(null);
  const [showSplash, setShowSplash] = useState(true);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState(preferredTheme);
  const [storageWarning, setStorageWarning] = useState(false);
  const [health, setHealth] = useState(null);
  const [welcomeLine] = useState(pickWelcomeLine);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => safeGetItem(SIDEBAR_COLLAPSED_KEY) === "true",
  );
  const [screen, setScreen] = useState(initialNav.current.screen);
  const [view, setView] = useState(initialNav.current.view || "planner");
  const [useSearch, setUseSearch] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [copyErrorId, setCopyErrorId] = useState(null);
  const [copyNotice, setCopyNotice] = useState("");
  const messagesEndRef = useRef(null);
  const chatAreaRef = useRef(null);
  const shouldStickRef = useRef(true);
  const inputRef = useRef(null);
  const menuButtonRef = useRef(null);
  const sidebarCloseRef = useRef(null);
  const sidebarRef = useRef(null);
  const requestRef = useRef(null);
  const screenRef = useRef(initialNav.current.screen);

  const finishSplash = useCallback(() => setShowSplash(false), []);
  const isGhost = activeChatId === GHOST_CHAT_ID;
  const activeChat = isGhost
    ? ghostChat
    : chats.find((chat) => chat.id === activeChatId) ?? chats[0];
  const messages = activeChat?.messages ?? [];
  const loading = loadingChatId !== null;
  const groupedChats = useMemo(() => groupChats(chats), [chats]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute(
      "content",
      theme === "dark" ? "#050a0d" : "#e8f1f2",
    );
    safeSetItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    function syncFromHash() {
      const next = parseLocation();
      if (!next) return;
      if (next.screen !== screenRef.current) {
        window.scrollTo({ top: 0, behavior: "auto" });
      }
      screenRef.current = next.screen;
      setScreen(next.screen);
      if (next.view) setView(next.view);
      setSidebarOpen(false);
    }

    window.addEventListener("hashchange", syncFromHash);
    return () => window.removeEventListener("hashchange", syncFromHash);
  }, []);

  useEffect(() => {
    safeSetItem(SIDEBAR_COLLAPSED_KEY, String(sidebarCollapsed));
  }, [sidebarCollapsed]);

  useEffect(() => {
    setStorageWarning(!safeSetItem(CHATS_KEY, JSON.stringify(chats.map(serializeChat))));
  }, [chats]);

  useEffect(() => {
    if (activeChatId !== GHOST_CHAT_ID) {
      safeSetItem(ACTIVE_CHAT_KEY, activeChatId);
    }
  }, [activeChatId]);

  useEffect(() => {
    if (
      activeChatId !== GHOST_CHAT_ID &&
      !chats.some((chat) => chat.id === activeChatId)
    ) {
      setActiveChatId(chats[0]?.id ?? makeChat().id);
    }
  }, [chats, activeChatId]);

  useEffect(() => {
    let cancelled = false;

    async function loadStatus() {
      try {
        const result = await getHealth();
        if (!cancelled) setHealth(result);
      } catch {
        if (!cancelled) setHealth(null);
      }
    }

    loadStatus();
    const interval = window.setInterval(loadStatus, 30000);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    const sidebar = sidebarRef.current;
    if (!sidebar) return undefined;
    const media = window.matchMedia("(max-width: 900px)");
    const sync = () => {
      sidebar.inert = sidebarCollapsed || (media.matches && !sidebarOpen);
    };
    sync();
    media.addEventListener?.("change", sync);
    return () => media.removeEventListener?.("change", sync);
  }, [sidebarOpen, sidebarCollapsed, screen]);

  useEffect(() => {
    if (!sidebarOpen) return undefined;
    const compact = window.matchMedia("(max-width: 900px)").matches;
    if (!compact) return undefined;

    const sidebar = sidebarRef.current;
    if (!sidebar) return undefined;
    const focusables = () =>
      [...sidebar.querySelectorAll(
        'button, [href], input, textarea, select, [tabindex]:not([tabindex="-1"])',
      )].filter((element) => !element.disabled && element.offsetParent !== null);

    const timer = window.setTimeout(() => sidebarCloseRef.current?.focus(), 0);
    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeSidebar();
        return;
      }
      if (event.key !== "Tab") return;
      const items = focusables();
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [sidebarOpen]);

  useEffect(() => {
    shouldStickRef.current = true;
  }, [activeChatId]);

  useEffect(() => {
    const area = chatAreaRef.current;
    if (!area) return undefined;
    const onScroll = () => {
      shouldStickRef.current =
        area.scrollHeight - area.scrollTop - area.clientHeight < 120;
    };
    area.addEventListener("scroll", onScroll, { passive: true });
    return () => area.removeEventListener("scroll", onScroll);
  }, [view, screen]);

  useEffect(() => {
    if (!shouldStickRef.current) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    messagesEndRef.current?.scrollIntoView({
      behavior: reduce ? "auto" : "smooth",
      block: "end",
    });
  }, [messages.length, loadingChatId, screen]);

  useEffect(() => {
    if (!copiedId) return undefined;
    const timer = window.setTimeout(() => setCopiedId(null), 1600);
    return () => window.clearTimeout(timer);
  }, [copiedId]);

  useEffect(() => {
    if (!copyErrorId) return undefined;
    const timer = window.setTimeout(() => setCopyErrorId(null), 2200);
    return () => window.clearTimeout(timer);
  }, [copyErrorId]);

  useEffect(() => {
    if (!copyNotice) return undefined;
    const timer = window.setTimeout(() => setCopyNotice(""), 2200);
    return () => window.clearTimeout(timer);
  }, [copyNotice]);

  useEffect(() => {
    const textarea = inputRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`;
  }, [input]);

  function isCompactLayout() {
    return window.matchMedia("(max-width: 900px)").matches;
  }

  function switchView(nextView) {
    setView(nextView);
    if (window.location.hash !== `#/${nextView}`) {
      window.history.replaceState(null, "", `#/${nextView}`);
    }
  }

  function openSidebar() {
    if (isCompactLayout()) {
      setSidebarOpen(true);
      return;
    }
    setSidebarCollapsed(false);
  }

  function closeSidebar() {
    if (isCompactLayout()) {
      setSidebarOpen(false);
      menuButtonRef.current?.focus();
      return;
    }
    setSidebarCollapsed(true);
    window.requestAnimationFrame(() => menuButtonRef.current?.focus());
  }

  function mutateChat(chatId, updater) {
    if (chatId === GHOST_CHAT_ID) {
      setGhostChat((chat) => updater(chat));
      return;
    }
    setChats((current) =>
      current.map((chat) => (chat.id === chatId ? updater(chat) : chat)),
    );
  }

  function addUserMessage(chatId, message) {
    mutateChat(chatId, (chat) => {
      const shouldTitle = chat.messages.length === 0 && chat.title === "New chat";
      return {
        ...chat,
        messages: [...chat.messages, message],
        title: shouldTitle ? titleFromMessage(message.content) : chat.title,
        updatedAt: Date.now(),
      };
    });
  }

  function addAssistantMessage(chatId, message) {
    mutateChat(chatId, (chat) => ({
      ...chat,
      messages: [...chat.messages, message],
      updatedAt: Date.now(),
    }));
  }

  function abortPendingRequest() {
    const pending = requestRef.current;
    if (!pending) return;
    pending.controller.abort();
    requestRef.current = null;
    setLoadingChatId(null);
  }

  async function sendMessage(raw) {
    const text = raw.trim();
    if (!text || loading) return;
    abortPendingRequest();

    const chatId = activeChatId;
    const targetChat = isGhost
      ? ghostChat
      : chats.find((chat) => chat.id === chatId);
    if (!targetChat) return;

    setError("");
    setInput("");
    addUserMessage(chatId, { id: makeId(), role: "user", content: text });
    const controller = new AbortController();
    const requestId = makeId();
    requestRef.current = { controller, requestId, chatId };
    setLoadingChatId(chatId);

    try {
      const data = await sendChat(
        {
          message: text,
          session_id: targetChat.sessionId,
          max_new_tokens: GENERATION.maxNewTokens,
          temperature: GENERATION.temperature,
          top_k: GENERATION.topK,
          top_p: GENERATION.topP,
          repetition_penalty: GENERATION.repetitionPenalty,
          use_search: useSearch,
        },
        { signal: controller.signal },
      );
      if (requestRef.current?.requestId !== requestId) return;
      addAssistantMessage(chatId, {
        id: makeId(),
        role: "assistant",
        content: data.response,
        meta: data,
      });
    } catch (err) {
      if (err.name !== "AbortError" && requestRef.current?.requestId === requestId) {
        setError(err.message || "Could not reach the model.");
      }
    } finally {
      if (requestRef.current?.requestId === requestId) {
        requestRef.current = null;
        setLoadingChatId(null);
        inputRef.current?.focus();
      }
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    sendMessage(input);
  }

  function handleKeyDown(event) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  }

  function applySuggestion(prompt) {
    setInput(prompt);
    inputRef.current?.focus();
  }

  function newChat() {
    abortPendingRequest();
    const chat = makeChat();
    setChats((current) => [chat, ...current]);
    setActiveChatId(chat.id);
    setView("chat");
    setError("");
    setInput("");
    setSidebarOpen(false);
    inputRef.current?.focus();
  }

  function openGhostChat() {
    abortPendingRequest();
    setActiveChatId(GHOST_CHAT_ID);
    setView("chat");
    setError("");
    setInput("");
    setSidebarOpen(false);
    inputRef.current?.focus();
  }

  function selectChat(chatId) {
    abortPendingRequest();
    setActiveChatId(chatId);
    setView("chat");
    setError("");
    setInput("");
    setSidebarOpen(false);
  }

  function clearActiveChat() {
    abortPendingRequest();
    mutateChat(activeChatId, (chat) => ({
      ...chat,
      messages: [],
      title: chat.isGhost ? chat.title : "New chat",
      sessionId: makeId(),
      updatedAt: Date.now(),
    }));
    setError("");
    setInput("");
  }

  function deleteChat(chatId) {
    if (chatId === GHOST_CHAT_ID) {
      abortPendingRequest();
      setGhostChat(makeGhostChat());
      if (isGhost) setActiveChatId(chats[0].id);
      return;
    }

    const target = chats.find((chat) => chat.id === chatId);
    if (!target) return;
    if (!window.confirm(`Delete “${target.title}”? This cannot be undone.`)) return;
    if (requestRef.current?.chatId === chatId) abortPendingRequest();

    const remaining = chats.filter((chat) => chat.id !== chatId);
    if (remaining.length === 0) {
      const chat = makeChat();
      setChats([chat]);
      setActiveChatId(chat.id);
      return;
    }

    setChats(remaining);
    if (activeChatId === chatId) setActiveChatId(remaining[0].id);
  }

  function renameChat(chatId) {
    if (chatId === GHOST_CHAT_ID) return;
    const chat = chats.find((item) => item.id === chatId);
    if (!chat) return;
    const next = window.prompt("Rename chat", chat.title);
    if (!next?.trim()) return;
    setChats((current) =>
      current.map((item) =>
        item.id === chatId ? { ...item, title: next.trim() } : item,
      ),
    );
  }

  async function copyMessage(message) {
    if (await copyText(message.content)) {
      setCopyErrorId(null);
      setCopiedId(message.id);
      setCopyNotice("Copied to clipboard.");
      return;
    }
    setCopiedId(null);
    setCopyErrorId(message.id);
    setCopyNotice("Couldn't copy to clipboard.");
  }

  if (screen === "home") {
    return (
      <>
        {showSplash && <SplashScreen onDone={finishSplash} />}
        <HomePage
          theme={theme}
          health={health}
          onToggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
        />
      </>
    );
  }

  return (
    <>
      {showSplash && <SplashScreen onDone={finishSplash} />}
      <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <p className="sr-only" role="status" aria-live="polite">
        {copyNotice}
      </p>
      <aside
        ref={sidebarRef}
        id="app-sidebar"
        className={`sidebar ${sidebarOpen ? "is-open" : ""}`}
        aria-label="Workspace navigation"
      >
        <div className="sidebar-header">
          <a
            className="brand brand-home"
            href="#/"
            aria-label="Planever.ai — back to homepage"
            title="Back to homepage"
          >
            <span className="brand-mark" aria-hidden="true">
              <BrandMark />
            </span>
            <div className="brand-copy">
              <strong>Planever.ai</strong>
              <span className="brand-meta">Local AI workspace</span>
            </div>
          </a>
          <button
            ref={sidebarCloseRef}
            type="button"
            className="icon-button sidebar-close"
            onClick={closeSidebar}
            aria-label="Close sidebar"
          >
            <CloseIcon />
          </button>
        </div>

        <div className="view-switch" role="group" aria-label="App view" data-view={view}>
          <span className="view-switch-thumb" aria-hidden="true" />
          <button
            type="button"
            className={view === "planner" ? "active" : ""}
            aria-pressed={view === "planner"}
            onClick={() => switchView("planner")}
          >
            Route Planner
          </button>
          <button
            type="button"
            className={view === "chat" ? "active" : ""}
            aria-pressed={view === "chat"}
            onClick={() => switchView("chat")}
          >
            Chat
          </button>
        </div>

        <div className="sidebar-scroll">
          {view === "planner" ? (
            <section className="panel planner-panel">
              <span className="panel-kicker">What this does</span>
              <h2>Plan the whole journey.</h2>
              <p>
                Compare trains, buses, autos, and last-mile options with clear
                times, fares, and confidence.
              </p>
              <div className="planner-tips">
                <div>
                  <span className="tip-icon" aria-hidden="true">
                    <ArrowsLeftRightIcon />
                  </span>
                  <div className="tip-copy">
                    <strong>Multiple options</strong>
                    <span>Fastest, cheapest, fewest changes, and comfortable routes.</span>
                  </div>
                </div>
                <div>
                  <span className="tip-icon" aria-hidden="true">
                    <WalkIcon />
                  </span>
                  <div className="tip-copy">
                    <strong>Real-world legs</strong>
                    <span>Station to bus stand to rickshaw to destination.</span>
                  </div>
                </div>
                <div>
                  <span className="tip-icon" aria-hidden="true">
                    <ShieldCheckIcon />
                  </span>
                  <div className="tip-copy">
                    <strong>Honest estimates</strong>
                    <span>Indicative timings and fares with clear confirmation notes.</span>
                  </div>
                </div>
              </div>
            </section>
          ) : (
            <section className="panel chat-panel">
              <button type="button" className="new-chat-button" onClick={newChat}>
                <PlusIcon />
                New chat
              </button>

              <div className="history-heading">
                <h2>Chats</h2>
                <span>{chats.length}</span>
              </div>

              <div className="chat-history">
                {groupedChats.map((group) => (
                  <div className="history-group" key={group.label}>
                    <div className="history-group-label">{group.label}</div>
                    {group.chats.map((chat) => (
                      <div className="chat-row" key={chat.id}>
                        <button
                          type="button"
                          className={`chat-item ${chat.id === activeChatId ? "active" : ""}`}
                          onClick={() => selectChat(chat.id)}
                          title={chat.title}
                        >
                          <span className="chat-item-title">{chat.title}</span>
                        </button>
                        <div className="chat-row-actions">
                          <button
                            type="button"
                            className="chat-action"
                            onClick={() => renameChat(chat.id)}
                            aria-label={`Rename ${chat.title}`}
                            title="Rename"
                          >
                            <PencilIcon />
                          </button>
                          <button
                            type="button"
                            className="chat-action danger"
                            onClick={() => deleteChat(chat.id)}
                            aria-label={`Delete ${chat.title}`}
                            title="Delete"
                          >
                            <TrashIcon />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>

        <div className="sidebar-footer">
          <div className={`sidebar-health ${health ? "online" : "offline"}`}>
            <span className={`status-dot ${health ? "online" : "offline"}`} />
            <div>
              <strong>{health ? "Local model ready" : "Model offline"}</strong>
              <span>
                {health
                  ? `${health.device?.toUpperCase() || "CPU"} · ${health.stage?.toUpperCase() || "SFT"}`
                  : "Start the local server to plan routes"}
              </span>
            </div>
          </div>
          <p>Chats stay in this browser until you delete them.</p>
        </div>
      </aside>

      {sidebarOpen && (
        <button
          type="button"
          className="sidebar-overlay"
          onClick={closeSidebar}
          aria-label="Close sidebar"
        />
      )}

      <main className="main" id="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button
              ref={menuButtonRef}
              type="button"
              className="icon-button menu-button"
              onClick={openSidebar}
              aria-label="Open sidebar"
              aria-expanded={sidebarOpen}
              aria-controls="app-sidebar"
            >
              <SidebarIcon />
            </button>
            <div className="topbar-title">
              <div className="topbar-heading">
                <span className="topbar-kicker">
                  {view === "planner"
                    ? "Route planner"
                    : isGhost
                      ? "Temporary chat"
                      : "Conversation"}
                </span>
                <h1>
                  {view === "planner" ? "India Trip Planner" : activeChat?.title || "Planever.ai"}
                </h1>
              </div>
              {view === "chat" && isGhost && <span className="ghost-pill">Temporary</span>}
              <span
                className={`status-pill ${health ? "online" : "offline"}`}
                role="status"
                aria-label={health ? "Backend ready" : "Backend offline"}
              >
                <span className={`status-dot ${health ? "online" : "offline"}`} />
                <span className="status-text">{health ? "Ready" : "Offline"}</span>
              </span>
            </div>
          </div>
          <div className="topbar-actions">
            <a
              className="icon-button workspace-home-button"
              href="#/"
              aria-label="Back to homepage"
              title="Back to homepage"
            >
              <HomeIcon />
            </a>
            {view === "chat" && (
              <button
                type="button"
                className={`ghost-chat-top ${isGhost ? "active" : ""}`}
                onClick={openGhostChat}
                title="Ghost Chat (temporary, not saved)"
                aria-label="Open Ghost Chat"
              >
                <GhostIcon />
                <span>Ghost</span>
              </button>
            )}
            <button
              type="button"
              className="icon-button theme-toggle"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? <SunIcon /> : <MoonIcon />}
            </button>
            {view === "chat" && (
              <button
                type="button"
                className="icon-button"
                onClick={clearActiveChat}
                disabled={messages.length === 0}
                aria-label="Clear chat"
              >
                <TrashIcon />
              </button>
            )}
          </div>
        </header>

        {view === "planner" ? (
          <TripPlanner />
        ) : (
          <>
            <div className="chat-area" ref={chatAreaRef}>
              <div
                className="messages"
                role="log"
                aria-live="polite"
                aria-relevant="additions text"
                aria-busy={loadingChatId === activeChatId}
                aria-label="Conversation"
              >
                {messages.length === 0 ? (
                  <EmptyState
                    welcomeLine={welcomeLine}
                    ghost={isGhost}
                    onSuggestion={applySuggestion}
                  />
                ) : (
                  messages.map((message) => (
                    <Message
                      key={message.id}
                      message={message}
                      theme={theme}
                      copied={copiedId === message.id}
                      copyFailed={copyErrorId === message.id}
                      onCopy={copyMessage}
                      onFeedback={sendMessage}
                    />
                  ))
                )}
                {loadingChatId === activeChatId && <TypingIndicator />}
                <div ref={messagesEndRef} />
              </div>
            </div>

            <div className="composer-wrap">
              <p className="sr-only" role="status" aria-live="polite">
                {loadingChatId === activeChatId ? "Generating response…" : ""}
              </p>
              {error && (
                <div className="error-banner" role="alert">
                  <AlertIcon />
                  <span>{error}</span>
                  <button
                    type="button"
                    onClick={() => setError("")}
                    aria-label="Dismiss error"
                  >
                    <CloseIcon />
                  </button>
                </div>
              )}
              <form className="composer" onSubmit={handleSubmit}>
                <textarea
                  ref={inputRef}
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask about programming, databases, algorithms..."
                  rows={1}
                  maxLength={4000}
                  aria-label="Message"
                  aria-describedby="composer-hint"
                />
                {loading ? (
                  <button
                    type="button"
                    className="send-button stop-button"
                    onClick={abortPendingRequest}
                    aria-label="Stop generating"
                    title="Stop generating"
                  >
                    <StopIcon />
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="send-button"
                    disabled={!input.trim()}
                    aria-label="Send message"
                  >
                    <SendIcon />
                  </button>
                )}
              </form>
              <p className="composer-note" id="composer-hint">
                <label className="search-toggle">
                  <input
                    type="checkbox"
                    checked={useSearch}
                    onChange={(event) => setUseSearch(event.target.checked)}
                  />
                  Search web
                </label>
                <span>
                  {storageWarning ? "Storage unavailable · changes are temporary · " : ""}
                  {isGhost ? "Ghost Chat is not saved · " : ""}
                  Enter to send · Shift + Enter for a new line
                </span>
              </p>
            </div>
          </>
        )}
      </main>
      </div>
    </>
  );
}

function EmptyState({ welcomeLine, ghost, onSuggestion }) {
  return (
    <div className="empty-state">
      <span className="empty-kolam" aria-hidden="true" />
      <div className="empty-badge">
        {ghost ? <GhostIcon /> : <SparkIcon />}
        <span>{ghost ? "Temporary conversation" : "Local intelligence, ready when you are"}</span>
      </div>
      <h2>{welcomeLine}</h2>
      <p>
        Ask about programming, databases, algorithms, or computer science. Answers are generated
        on this machine.
      </p>
      <p className="empty-privacy">
        Web results, when used, come from Wikipedia and Tavily. Chats are saved in this browser
        until you delete them.
      </p>
      {ghost && <p className="ghost-note">Ghost Chat stays in this tab and disappears on refresh.</p>}
      <div className="suggestion-heading">
        <span>Try a prompt</span>
        <span>4 ideas</span>
      </div>
      <div className="suggestions">
        {SUGGESTIONS.map((suggestion) => (
          <button
            key={suggestion}
            type="button"
            className="suggestion"
            onClick={() => onSuggestion(suggestion)}
          >
            <span>{suggestion}</span>
            <span className="suggestion-arrow" aria-hidden="true">
              <ChevronRightIcon />
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <article className="message assistant">
      <div className="message-body">
        <div className="message-author">Planever.ai</div>
        <div className="typing-card" aria-hidden="true">
          <div className="typing">
            <span />
            <span />
            <span />
          </div>
          <div className="typing-lines" aria-hidden="true">
            <span />
            <span />
            <span className="short" />
          </div>
        </div>
      </div>
    </article>
  );
}

function Message({ message, theme, copied, copyFailed, onCopy, onFeedback }) {
  const isUser = message.role === "user";
  const isJoke = message.meta?.intent?.startsWith("joke");
  return (
    <article className={`message ${isUser ? "user" : "assistant"}`}>
      <div className="message-body">
        {!isUser && <div className="message-author">Planever.ai</div>}
        <div className="bubble">
          {isUser ? (
            <p>{message.content}</p>
          ) : (
            <MarkdownMessage content={message.content} theme={theme} />
          )}
        </div>
        <div className="message-meta">
          <button
            type="button"
            className={`meta-button ${copyFailed ? "failed" : ""}`}
            onClick={() => onCopy(message)}
            aria-label={
              copyFailed ? "Copy failed" : copied ? "Copied to clipboard" : "Copy message"
            }
          >
            {copied ? <CheckIcon /> : <CopyIcon />}
            {copied ? "Copied" : copyFailed ? "Couldn't copy" : "Copy"}
          </button>
          {!isUser && message.meta?.intent === "joke" && isJoke && (
            <>
              <button
                type="button"
                className="meta-button"
                onClick={() => onFeedback("not funny")}
              >
                Not funny
              </button>
              <button
                type="button"
                className="meta-button"
                onClick={() => onFeedback("tell me another joke")}
              >
                Another
              </button>
            </>
          )}
        </div>
      </div>
    </article>
  );
}

