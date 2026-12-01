const state = {
  messages: [],
  pendingFiles: [],
  documents: [],
  isChatBusy: false,
  isUploadBusy: false,
};

const els = {
  metaColorScheme: document.querySelector('meta[name="color-scheme"]'),
  themeToggle: document.getElementById("theme-toggle"),
  sidebar: document.getElementById("library-drawer"),
  sidebarToggle: document.getElementById("sidebar-toggle"),
  closeDrawerBtn: document.getElementById("close-drawer-btn"),
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  workspace: document.getElementById("workspace"),
  uploadForm: document.getElementById("upload-form"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  selectedFilesList: document.getElementById("selected-files-list"),
  uploadSubmit: document.getElementById("upload-submit"),
  uploadProgress: document.getElementById("upload-progress"),
  uploadFeedback: document.getElementById("upload-feedback"),
  libraryCount: document.getElementById("library-count"),
  libraryEmpty: document.getElementById("library-empty"),
  documentList: document.getElementById("document-list"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
  statusBadge: document.getElementById("status-badge"),
  statusText: document.getElementById("status-text"),
  apiWarningBanner: document.getElementById("api-warning-banner"),
  chatFeed: document.getElementById("chat-feed"),
  welcomeCard: document.getElementById("welcome-card"),
  messagesList: document.getElementById("messages-list"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  sendBtn: document.getElementById("send-btn"),
  liveAnnouncer: document.getElementById("live-announcer"),
};

const darkSchemeQuery = window.matchMedia("(prefers-color-scheme: dark)");

function announce(text) {
  els.liveAnnouncer.textContent = "";
  window.setTimeout(() => {
    els.liveAnnouncer.textContent = text;
  }, 40);
}

function getSystemScheme() {
  return darkSchemeQuery.matches ? "dark" : "light";
}

function getStoredScheme() {
  try {
    const value = localStorage.getItem("color-scheme");
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

function applySchemeToMeta(scheme) {
  els.metaColorScheme.content = scheme ?? "light dark";
  const resolved = scheme ?? getSystemScheme();
  const nextLabel = resolved === "dark" ? "Switch to light theme" : "Switch to dark theme";
  els.themeToggle.setAttribute("aria-label", nextLabel);
}

function toggleColorScheme() {
  const currentRendered = getStoredScheme() ?? getSystemScheme();
  const target = currentRendered === "dark" ? "light" : "dark";
  const systemScheme = getSystemScheme();

  try {
    if (target === systemScheme) {
      localStorage.removeItem("color-scheme");
      applySchemeToMeta(null);
    } else {
      localStorage.setItem("color-scheme", target);
      applySchemeToMeta(target);
    }
  } catch {
    applySchemeToMeta(target === systemScheme ? null : target);
  }
}

function formatBytes(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setDrawerOpen(open) {
  const isMobile = window.matchMedia("(max-width: 860px)").matches;
  if (!isMobile) {
    els.sidebar.classList.remove("is-open");
    els.drawerBackdrop.hidden = true;
    els.workspace.inert = false;
    els.sidebarToggle.setAttribute("aria-expanded", "false");
    return;
  }

  els.sidebar.classList.toggle("is-open", open);
  els.drawerBackdrop.hidden = !open;
  els.workspace.inert = open;
  els.sidebarToggle.setAttribute("aria-expanded", String(open));

  if (open) {
    els.closeDrawerBtn.focus();
  } else {
    els.sidebarToggle.focus();
  }
}

function appendInlineFormatted(parent, text) {
  const tokenPattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;

  for (const match of text.matchAll(tokenPattern)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      parent.append(document.createTextNode(text.slice(lastIndex, start)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.append(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.append(code);
    }
    lastIndex = start + token.length;
  }

  if (lastIndex < text.length) {
    parent.append(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderTextSegment(container, segment) {
  const lines = segment.split(/\r?\n/);
  let listEl = null;
  let listType = null;
  let paragraphLines = [];

  const flushParagraph = () => {
    if (!paragraphLines.length) return;
    const p = document.createElement("p");
    paragraphLines.forEach((line, index) => {
      if (index > 0) p.append(document.createElement("br"));
      appendInlineFormatted(p, line);
    });
    container.append(p);
    paragraphLines = [];
  };

  const flushList = () => {
    if (!listEl) return;
    container.append(listEl);
    listEl = null;
    listType = null;
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    const bulletMatch = line.match(/^\s*[-*]\s+(.+)$/);
    const orderedMatch = line.match(/^\s*\d+\.\s+(.+)$/);

    if (!line.trim()) {
      flushParagraph();
      flushList();
      continue;
    }

    if (bulletMatch) {
      flushParagraph();
      if (listType !== "ul") {
        flushList();
        listEl = document.createElement("ul");
        listType = "ul";
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, bulletMatch[1]);
      listEl.append(li);
      continue;
    }

    if (orderedMatch) {
      flushParagraph();
      if (listType !== "ol") {
        flushList();
        listEl = document.createElement("ol");
        listType = "ol";
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, orderedMatch[1]);
      listEl.append(li);
      continue;
    }

    flushList();
    paragraphLines.push(line);
  }

  flushParagraph();
  flushList();
}

function renderFormattedText(container, text) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("```") && part.endsWith("```")) {
      const inner = part.slice(3, -3).replace(/^\w+\r?\n/, "");
      const pre = document.createElement("pre");
      pre.setAttribute("role", "region");
      pre.setAttribute("aria-label", "Code example");
      pre.tabIndex = 0;
      const code = document.createElement("code");
      code.textContent = inner.trimEnd();
      pre.append(code);
      container.append(pre);
    } else {
      renderTextSegment(container, part);
    }
  }
}

function createMessageElement(message) {
  const row = document.createElement("article");
  row.className = "message-row";
  row.dataset.role = message.role;
  if (message.isError) {
    row.dataset.error = "true";
  }

  const roleLabel = document.createElement("span");
  roleLabel.className = "message-role-label";
  roleLabel.textContent = message.role === "user" ? "You" : "AI Tutor";

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";

  const content = document.createElement("div");
  content.className = "message-content";
  if (message.role === "user") {
    const p = document.createElement("p");
    p.textContent = message.content;
    content.append(p);
  } else {
    renderFormattedText(content, message.content);
  }
  bubble.append(content);

  if (message.role === "assistant" && Array.isArray(message.sources) && message.sources.length) {
    const sourcesRow = document.createElement("div");
    sourcesRow.className = "sources-row";
    const prefix = document.createElement("span");
    prefix.textContent = "Sources:";
    sourcesRow.append(prefix);

    for (const source of message.sources) {
      const pill = document.createElement("span");
      pill.className = "source-pill";
      pill.textContent = source;
      sourcesRow.append(pill);
    }
    bubble.append(sourcesRow);
  }

  if (message.role === "assistant" && !message.isError) {
    const details = document.createElement("details");
    details.className = "chunks-disclosure";

    const summary = document.createElement("summary");
    summary.textContent = "Inspect retrieved study material";
    details.append(summary);

    const body = document.createElement("div");
    body.className = "chunks-body";
    const chunks = Array.isArray(message.chunks) ? message.chunks : [];

    if (!chunks.length) {
      const empty = document.createElement("p");
      empty.className = "muted-note";
      empty.textContent = "No study material was retrieved for this question.";
      body.append(empty);
    } else {
      for (const chunk of chunks) {
        const card = document.createElement("div");
        card.className = "chunk-card";

        const label = document.createElement("div");
        label.className = "chunk-label";
        label.textContent = `Chunk ${chunk.index} — ${chunk.label}`;

        const text = document.createElement("p");
        text.className = "chunk-text";
        text.textContent = chunk.content;

        card.append(label, text);
        body.append(card);
      }
    }

    details.append(body);
    bubble.append(details);
  }

  row.append(roleLabel, bubble);
  return row;
}

function createTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row";
  row.dataset.role = "assistant";
  row.id = "typing-indicator";

  const label = document.createElement("span");
  label.className = "message-role-label";
  label.textContent = "AI Tutor";

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const dots = document.createElement("div");
  dots.className = "typing-dots";
  dots.setAttribute("aria-label", "AI Tutor is thinking");
  for (let i = 0; i < 3; i += 1) {
    dots.append(document.createElement("span"));
  }
  bubble.append(dots);
  row.append(label, bubble);
  return row;
}

function scrollToBottom() {
  els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
}

function renderMessages({ showTyping = false } = {}) {
  const hasMessages = state.messages.length > 0 || showTyping;
  els.welcomeCard.hidden = hasMessages;

  const nodes = state.messages.map((msg) => createMessageElement(msg));
  if (showTyping) {
    nodes.push(createTypingIndicator());
  }
  els.messagesList.replaceChildren(...nodes);
  scrollToBottom();
}

function renderSelectedFiles() {
  if (!state.pendingFiles.length) {
    els.selectedFilesList.hidden = true;
    els.selectedFilesList.replaceChildren();
    els.uploadSubmit.disabled = true;
    return;
  }

  const items = state.pendingFiles.map((file) => {
    const li = document.createElement("li");
    li.className = "selected-file-item";

    const name = document.createElement("span");
    name.className = "selected-file-name";
    name.textContent = file.name;

    const size = document.createElement("span");
    size.className = "muted-note";
    size.textContent = formatBytes(file.size);

    li.append(name, size);
    return li;
  });

  els.selectedFilesList.replaceChildren(...items);
  els.selectedFilesList.hidden = false;
  els.uploadSubmit.disabled = state.isUploadBusy;
}

function renderUploadFeedback(results) {
  const items = results.map((item) => {
    const li = document.createElement("li");
    li.className = "feedback-item";
    li.dataset.status = item.status || "info";
    li.textContent = item.message;
    return li;
  });
  els.uploadFeedback.replaceChildren(...items);
}

function createTrashSvg() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");

  const paths = [
    "M3 6h18",
    "M8 6V4h8v2",
    "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6",
  ];
  for (const d of paths) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

function renderDocuments(documents) {
  state.documents = documents;
  els.libraryCount.textContent = String(documents.length);

  if (!documents.length) {
    els.libraryEmpty.hidden = false;
    els.documentList.hidden = true;
    els.documentList.replaceChildren();
    return;
  }

  els.libraryEmpty.hidden = true;
  els.documentList.hidden = false;

  const items = documents.map((doc) => {
    const li = document.createElement("li");
    li.className = "document-item";

    const meta = document.createElement("div");
    meta.className = "document-meta";

    const name = document.createElement("span");
    name.className = "document-name";
    name.textContent = doc.filename;

    const details = document.createElement("span");
    details.className = "document-details";
    const sizeText = doc.size_bytes !== null ? ` · ${formatBytes(doc.size_bytes)}` : "";
    details.textContent = `${doc.file_type} · ${doc.chunks} chunks${sizeText}`;

    meta.append(name, details);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "doc-remove-btn";
    removeBtn.setAttribute("aria-label", `Remove ${doc.filename}`);
    removeBtn.append(createTrashSvg());
    removeBtn.addEventListener("click", () => handleDeleteDocument(doc.filename, removeBtn));

    li.append(meta, removeBtn);
    return li;
  });

  els.documentList.replaceChildren(...items);
}

async function fetchStatusAndDocuments() {
  try {
    const [healthResp, docsResp] = await Promise.all([
      fetch("/api/health", { signal: AbortSignal.timeout(10_000) }),
      fetch("/api/documents", { signal: AbortSignal.timeout(10_000) }),
    ]);

    if (healthResp.ok) {
      const health = await healthResp.json();
      els.statusBadge.dataset.ready = String(Boolean(health.api_key_configured));
      els.apiWarningBanner.hidden = Boolean(health.api_key_configured);
      els.statusText.textContent = health.api_key_configured
        ? `${health.document_count} doc${health.document_count === 1 ? "" : "s"} ready`
        : "API key missing";
    } else {
      els.statusBadge.dataset.ready = "false";
      els.statusText.textContent = "Server error";
    }

    if (docsResp.ok) {
      const data = await docsResp.json();
      renderDocuments(data.documents || []);
    }
  } catch {
    els.statusBadge.dataset.ready = "false";
    els.statusText.textContent = "Offline";
  }
}

function queueFiles(fileList) {
  const incoming = Array.from(fileList || []);
  const valid = [];
  const rejected = [];

  for (const file of incoming) {
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".pdf") || lower.endsWith(".txt")) {
      valid.push(file);
    } else {
      rejected.push({
        status: "error",
        message: `${file.name} was skipped (only PDF and TXT files are supported).`,
      });
    }
  }

  state.pendingFiles = valid;
  renderSelectedFiles();
  if (rejected.length) {
    renderUploadFeedback(rejected);
  }
}

async function handleUploadSubmit(event) {
  event.preventDefault();
  if (!state.pendingFiles.length || state.isUploadBusy) return;

  state.isUploadBusy = true;
  els.uploadSubmit.disabled = true;
  els.uploadProgress.hidden = false;
  els.uploadFeedback.replaceChildren();

  const formData = new FormData();
  for (const file of state.pendingFiles) {
    formData.append("files", file);
  }

  try {
    const response = await fetch("/api/documents/upload", {
      method: "POST",
      body: formData,
      signal: AbortSignal.timeout(120_000),
    });

    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      renderUploadFeedback([
        { status: "error", message: payload.detail || "Could not process uploaded files." },
      ]);
      announce("Document upload failed.");
      return;
    }

    renderUploadFeedback(payload.results || []);
    renderDocuments(payload.documents || []);
    state.pendingFiles = [];
    els.fileInput.value = "";
    renderSelectedFiles();
    await fetchStatusAndDocuments();
    announce("Study materials processed.");
  } catch (error) {
    renderUploadFeedback([
      {
        status: "error",
        message:
          error.name === "TimeoutError"
            ? "Upload timed out while embedding large documents."
            : "Network error while uploading documents.",
      },
    ]);
    announce("Document upload failed.");
  } finally {
    state.isUploadBusy = false;
    els.uploadProgress.hidden = true;
    els.uploadSubmit.disabled = state.pendingFiles.length === 0;
  }
}

async function handleDeleteDocument(filename, button) {
  button.disabled = true;
  try {
    const response = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
      signal: AbortSignal.timeout(15_000),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      renderUploadFeedback([
        { status: "error", message: payload.detail || `Could not remove ${filename}.` },
      ]);
      button.disabled = false;
      return;
    }

    renderDocuments(payload.documents || []);
    renderUploadFeedback([{ status: "info", message: `Removed ${filename} from library.` }]);
    await fetchStatusAndDocuments();
    announce(`Removed ${filename} from study library.`);
  } catch {
    button.disabled = false;
    renderUploadFeedback([{ status: "error", message: `Could not remove ${filename}.` }]);
  }
}

function autoResizeTextarea() {
  els.chatInput.style.height = "auto";
  els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 176)}px`;
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || state.isChatBusy) return;

  const history = state.messages
    .filter((item) => !item.isError)
    .slice(-6)
    .map((item) => ({ role: item.role, content: item.content }));

  state.messages.push({ role: "user", content: question });
  els.chatInput.value = "";
  autoResizeTextarea();

  state.isChatBusy = true;
  els.sendBtn.disabled = true;
  renderMessages({ showTyping: true });

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
      signal: AbortSignal.timeout(90_000),
    });
    const payload = await response.json().catch(() => ({}));

    if (!response.ok) {
      state.messages.push({
        role: "assistant",
        content: payload.detail || "Could not answer this question.",
        isError: true,
      });
      announce("Error answering question.");
    } else {
      state.messages.push({
        role: "assistant",
        content: payload.answer,
        sources: payload.sources || [],
        chunks: payload.chunks || [],
      });
      announce("AI Tutor replied.");
    }
  } catch (error) {
    state.messages.push({
      role: "assistant",
      content:
        error.name === "TimeoutError"
          ? "The request timed out while waiting for Gemini. Please try again."
          : "Could not reach the server. Check that the backend is running.",
      isError: true,
    });
    announce("Network error while asking question.");
  } finally {
    state.isChatBusy = false;
    els.sendBtn.disabled = false;
    renderMessages({ showTyping: false });
    els.chatInput.focus();
  }
}

function initEvents() {
  applySchemeToMeta(getStoredScheme());
  els.themeToggle.addEventListener("click", toggleColorScheme);

  darkSchemeQuery.addEventListener("change", () => {
    if (!getStoredScheme()) {
      applySchemeToMeta(null);
    }
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      applySchemeToMeta(getStoredScheme());
    }
  });

  els.sidebarToggle.addEventListener("click", () => setDrawerOpen(true));
  els.closeDrawerBtn.addEventListener("click", () => setDrawerOpen(false));
  els.drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && els.sidebar.classList.contains("is-open")) {
      setDrawerOpen(false);
    }
  });

  window.matchMedia("(max-width: 860px)").addEventListener("change", () => {
    setDrawerOpen(false);
  });

  els.fileInput.addEventListener("change", () => queueFiles(els.fileInput.files));

  ["dragenter", "dragover"].forEach((type) => {
    els.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((type) => {
    els.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("is-dragover");
    });
  });

  els.dropzone.addEventListener("drop", (event) => {
    if (event.dataTransfer?.files?.length) {
      queueFiles(event.dataTransfer.files);
    }
  });

  els.uploadForm.addEventListener("submit", handleUploadSubmit);

  els.clearChatBtn.addEventListener("click", () => {
    state.messages = [];
    renderMessages();
    setDrawerOpen(false);
    els.chatInput.focus();
    announce("Chat cleared.");
  });

  els.chatInput.addEventListener("input", autoResizeTextarea);

  // IME-safe Enter-to-submit with Safari keyCode 229 fallback
  els.chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      els.chatForm.requestSubmit();
    }
  });

  els.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(els.chatInput.value);
  });

  for (const chip of document.querySelectorAll(".prompt-chip")) {
    chip.addEventListener("click", () => {
      const prompt = chip.dataset.prompt || "";
      submitQuestion(prompt);
    });
  }
}

initEvents();
renderMessages();
fetchStatusAndDocuments();
