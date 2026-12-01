const uploadForm = document.getElementById("upload-form");
const pdfInput = document.getElementById("pdf-files");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const documentList = document.getElementById("document-list");
const chunkBadge = document.getElementById("chunk-badge");

const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const chatStatus = document.getElementById("chat-status");
const messagesEl = document.getElementById("messages");

function setStatus(el, text, isError = false) {
  el.textContent = text;
  el.classList.toggle("is-error", isError);
}

function renderDocuments(library) {
  const total = library.total_chunks || 0;
  chunkBadge.textContent = `${total} chunk${total === 1 ? "" : "s"}`;
  documentList.textContent = "";

  const docs = library.documents || [];
  if (docs.length === 0) {
    const empty = document.createElement("li");
    empty.className = "doc-empty";
    empty.textContent = "No PDFs indexed yet. Upload a PDF above to start.";
    documentList.appendChild(empty);
    return;
  }

  for (const doc of docs) {
    const item = document.createElement("li");
    item.className = "doc-item";

    const meta = document.createElement("div");
    meta.className = "doc-meta";

    const name = document.createElement("div");
    name.className = "doc-name";
    name.textContent = doc.filename;

    const stats = document.createElement("div");
    stats.className = "doc-stats";
    stats.textContent = `${doc.pages} page${doc.pages === 1 ? "" : "s"} · ${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"}`;

    meta.append(name, stats);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn-remove";
    removeBtn.textContent = "Remove";
    removeBtn.setAttribute("aria-label", `Remove ${doc.filename}`);
    removeBtn.addEventListener("click", () => deleteDocument(doc.filename));

    item.append(meta, removeBtn);
    documentList.appendChild(item);
  }
}

async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents");
    if (!res.ok) throw new Error("Failed to load documents.");
    const data = await res.json();
    renderDocuments(data);
  } catch (err) {
    setStatus(uploadStatus, err.message, true);
  }
}

async function deleteDocument(filename) {
  setStatus(uploadStatus, `Removing ${filename}...`);
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error("Could not remove document.");
    const data = await res.json();
    renderDocuments(data);
    setStatus(uploadStatus, `Removed ${filename}.`);
  } catch (err) {
    setStatus(uploadStatus, err.message, true);
  }
}

function appendMessage(role, text, sources = []) {
  const article = document.createElement("article");
  article.className = `message ${role === "user" ? "message-user" : "message-bot"}`;

  const roleEl = document.createElement("div");
  roleEl.className = "message-role";
  roleEl.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.className = "message-body";
  const p = document.createElement("p");
  p.textContent = text;
  body.appendChild(p);

  article.append(roleEl, body);

  if (sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";

    const summary = document.createElement("summary");
    summary.textContent = `Retrieved ${sources.length} source chunk${sources.length === 1 ? "" : "s"} from ChromaDB`;
    details.appendChild(summary);

    const list = document.createElement("ul");
    list.className = "sources-list";

    for (const src of sources) {
      const li = document.createElement("li");
      li.className = "source-item";

      const meta = document.createElement("div");
      meta.className = "source-meta";
      meta.textContent = `[${src.index}] ${src.source} — Page ${src.page} (similarity: ${src.similarity})`;

      const snippet = document.createElement("p");
      snippet.className = "source-snippet";
      snippet.textContent = src.text;

      li.append(meta, snippet);
      list.appendChild(li);
    }

    details.appendChild(list);
    article.appendChild(details);
  }

  messagesEl.appendChild(article);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!pdfInput.files || pdfInput.files.length === 0) {
    setStatus(uploadStatus, "Please select at least one PDF file.", true);
    pdfInput.focus();
    return;
  }

  const formData = new FormData();
  for (const file of pdfInput.files) {
    formData.append("files", file);
  }

  uploadBtn.disabled = true;
  setStatus(uploadStatus, "Loading PDF, chunking, embedding, and saving to ChromaDB...");

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Upload failed.");
    }

    renderDocuments(data.library);
    const totalAdded = data.indexed.reduce((sum, item) => sum + item.chunks_added, 0);
    setStatus(
      uploadStatus,
      `Indexed ${data.indexed.length} PDF(s) (${totalAdded} chunks added).`
    );
    uploadForm.reset();
  } catch (err) {
    setStatus(uploadStatus, err.message, true);
  } finally {
    uploadBtn.disabled = false;
  }
});

// IME-safe Enter-to-submit on the chat textarea (Shift+Enter inserts a newline)
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (event.isComposing || event.keyCode === 229) {
      return;
    }
    chatForm.requestSubmit();
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    setStatus(chatStatus, "Please enter a question.", true);
    questionInput.focus();
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  sendBtn.disabled = true;
  setStatus(chatStatus, "Retrieving relevant chunks and generating answer...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to generate answer.");
    }

    appendMessage("bot", data.answer, data.sources || []);
    setStatus(chatStatus, "");
  } catch (err) {
    appendMessage("bot", `Error: ${err.message}`);
    setStatus(chatStatus, err.message, true);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

fetchDocuments();
