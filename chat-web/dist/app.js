"use strict";

const icons = {
  plus: '<path d="M12 5v14M5 12h14"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/>',
  message: '<path d="M20 11.5a8 8 0 0 1-8.5 8L4 21l1.5-7.5A8 8 0 1 1 20 11.5Z"/>',
  computer: '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8m-4-4v4"/>',
  moon: '<path d="M20.5 13a8.5 8.5 0 0 1-9.5-9.5A8.5 8.5 0 1 0 20.5 13Z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  "chevron-down": '<path d="m6 9 6 6 6-6"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  sliders: '<path d="M4 7h3m4 0h9M4 17h9m4 0h3"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
  sparkles: '<path d="m12 3 2.8 6.2L21 12l-6.2 2.8L12 21l-2.8-6.2L3 12l6.2-2.8L12 3Zm7 0v4m-2-2h4"/>',
  compass: '<circle cx="12" cy="12" r="9"/><path d="m16 8-2.5 5.5L8 16l2.5-5.5L16 8Z"/>',
  leaf: '<path d="M20 3c1 12-4 18-11 16C3 17 2 10 7 7c4-3 8 0 13-4Z"/><path d="M4 21 15 10"/>',
  "arrow-up-right": '<path d="M6 18 18 6M6 6h12v12"/>',
  "arrow-up": '<path d="M12 20V4m-6 6 6-6 6 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.1"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 4v3"/>',
  x: '<path d="m6 6 12 12M6 18 18 6"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/>',
  retry: '<path d="M20 11a8 8 0 1 0-2.5 7M20 4v7h-7"/>',
  trash: '<path d="M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15m-8 4v7m4-7v7"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  shuffle: '<path d="M3 5h3c5 0 7 14 12 14h3m-4-4 4 4-4 3M3 19h3c2 0 3-2 4-4m4-6c1-2 2-4 4-4h3m-4-3 4 3-4 4"/>',
};
function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.message}</svg>`;
}
document.querySelectorAll("[data-icon]").forEach(el => el.innerHTML = icon(el.dataset.icon));
const $ = id => document.getElementById(id);
const defaults = {temperature: 0.85, top_p: 0.95, max_new_tokens: 256, seed: 43, use_history: true};
const qaDefaults = {temperature: 0, top_p: 0.95, max_new_tokens: 64, seed: 43, use_history: false};
const keys = {chats: "cs336-studio-chats-v1", settings: "cs336-studio-settings-v1", qaSettings: "cs336-studio-qa-settings-v1", theme: "cs336-studio-theme-v1"};
function readStorage(key, fallback) {
  try { const value = localStorage.getItem(key); return value ? JSON.parse(value) : fallback; } catch { return fallback; }
}
function uid() { return crypto.randomUUID(); }
function normalizeChats(value) {
  if (!Array.isArray(value)) return [];
  return value.filter(c => c && typeof c.id === "string" && typeof c.title === "string" && Array.isArray(c.messages)).slice(0, 100).map(c => ({
    id: c.id, title: c.title.slice(0, 100), model: typeof c.model === "string" ? c.model : "baseline",
    updated: typeof c.updated === "number" ? c.updated : Date.now(),
    messages: c.messages.filter(m => m && ["user", "assistant"].includes(m.role) && typeof m.content === "string").slice(-100).map(m => ({
      id: typeof m.id === "string" ? m.id : uid(), role: m.role, content: m.content.slice(0, 24000),
      model: typeof m.model === "string" ? m.model : c.model, meta: m.meta && typeof m.meta === "object" ? m.meta : {},
      error: typeof m.error === "string" ? m.error : "", interrupted: Boolean(m.interrupted),
    })),
  }));
}
const state = {chats: normalizeChats(readStorage(keys.chats, [])), active: null, models: [], model: "baseline", settings: {...defaults}, running: null, ready: false};
const storedSettings = readStorage(keys.settings, {});
if (storedSettings && typeof storedSettings === "object") {
  for (const [name, low, high] of [["temperature", 0, 2], ["top_p", 0.1, 1], ["max_new_tokens", 1, 2048], ["seed", 0, 4294967295]]) {
    if (typeof storedSettings[name] === "number" && Number.isFinite(storedSettings[name])) state.settings[name] = Math.min(high, Math.max(low, storedSettings[name]));
  }
  state.settings.max_new_tokens = Math.round(state.settings.max_new_tokens);
  state.settings.seed = Math.round(state.settings.seed);
  if (typeof storedSettings.use_history === "boolean") state.settings.use_history = storedSettings.use_history;
}
let toastTimer, saveTimer;
function toast(text) { $("toast").textContent = text; $("toast").hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").hidden = true, 2800); }
function saveChats() { clearTimeout(saveTimer); try { localStorage.setItem(keys.chats, JSON.stringify(state.chats)); } catch { toast("浏览器存储已满，当前会话可先导出保存。"); } }
function scheduleSave() { clearTimeout(saveTimer); saveTimer = setTimeout(saveChats, 450); }
function currentChat() { return state.chats.find(c => c.id === state.active); }
function modelName(id) { return state.models.find(m => m.id === id)?.name || "CS336"; }
function isQuestionModel(id=state.model) { return state.models.find(m => m.id === id)?.prompt_format === "short_qa_v1"; }
function modelDefaults() { return isQuestionModel() ? qaDefaults : defaults; }
function selectModelSettings() {
  const saved = readStorage(isQuestionModel() ? keys.qaSettings : keys.settings, {});
  state.settings = {...modelDefaults()};
  if (saved && typeof saved === "object") {
    for (const [name, low, high] of [["temperature", 0, 2], ["top_p", 0.1, 1], ["max_new_tokens", 1, 2048], ["seed", 0, 4294967295]]) {
      if (typeof saved[name] === "number" && Number.isFinite(saved[name])) state.settings[name] = Math.min(high, Math.max(low, saved[name]));
    }
    state.settings.max_new_tokens = Math.round(state.settings.max_new_tokens); state.settings.seed = Math.round(state.settings.seed);
    if (typeof saved.use_history === "boolean") state.settings.use_history = saved.use_history;
  }
  syncSettings();
}
function showError(text) { $("error-text").textContent = text; $("error-banner").hidden = false; }
function clearError() { $("error-banner").hidden = true; }
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme-button").innerHTML = icon(theme === "dark" ? "sun" : "moon");
  $("theme-button").setAttribute("aria-label", theme === "dark" ? "切换浅色主题" : "切换深色主题");
  try { localStorage.setItem(keys.theme, JSON.stringify(theme)); } catch { /* Session theme still works. */ }
}
setTheme(readStorage(keys.theme, "light") === "dark" ? "dark" : "light");

function renderSidebar() {
  const list = $("conversations"); list.replaceChildren();
  const term = $("search").value.toLowerCase().trim();
  const chats = [...state.chats].sort((a, b) => b.updated - a.updated).filter(c => c.title.toLowerCase().includes(term) || c.messages.some(m => m.content.toLowerCase().includes(term)));
  $("history-empty").hidden = chats.length > 0;
  $("history-empty").querySelector("p").textContent = term ? "没有找到会话" : "还没有会话";
  $("history-empty").querySelector("span:last-child").textContent = term ? "试试其他关键词。" : "从一个简单的想法开始。";
  for (const chat of chats) {
    const row = document.createElement("div"); row.className = "conversation-row" + (chat.id === state.active ? " active" : "");
    const button = document.createElement("button"); button.className = "conversation-link"; button.innerHTML = icon("message");
    const title = document.createElement("span"); title.textContent = chat.title; button.append(title); button.title = chat.title;
    if (chat.id === state.active) button.setAttribute("aria-current", "page");
    button.addEventListener("click", () => selectChat(chat.id));
    const remove = document.createElement("button"); remove.className = "conversation-delete icon-button"; remove.innerHTML = icon("trash"); remove.setAttribute("aria-label", `删除会话：${chat.title}`); remove.title = "删除会话";
    remove.addEventListener("click", () => {
      if (state.running?.chatId === chat.id) { toast("请先停止生成，再删除会话。"); return; }
      if (!window.confirm(`删除“${chat.title}”？此操作会移除浏览器中保存的会话。`)) return;
      state.chats = state.chats.filter(c => c.id !== chat.id); if (state.active === chat.id) state.active = null;
      saveChats(); renderSidebar(); renderMessages(); toast("会话已删除");
    });
    row.append(button, remove); list.append(row);
  }
  $("export-button").disabled = !currentChat()?.messages.length;
}

function scrollToEnd(force=false) {
  const area = $("conversation-area");
  if (force || area.scrollHeight - area.scrollTop - area.clientHeight < 180) area.scrollTop = area.scrollHeight;
}
function makeAction(name, label, onClick) {
  const button = document.createElement("button"); button.className = "icon-button"; button.innerHTML = icon(name); button.title = label; button.setAttribute("aria-label", label); button.addEventListener("click", onClick); return button;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("已复制文本"); } catch { toast("复制不可用，请选中文字后复制。"); }
}
function renderMessages() {
  const chat = currentChat(); const list = $("messages"); list.replaceChildren();
  const hasMessages = Boolean(chat?.messages.length); $("welcome").hidden = hasMessages; list.hidden = !hasMessages;
  if (!hasMessages) return;
  chat.messages.forEach((message, index) => {
    const article = document.createElement("article"); article.className = "message " + (message.role === "user" ? "user-message" : "assistant-message"); article.dataset.id = message.id;
    if (message.role === "user") {
      const bubble = document.createElement("div"); bubble.className = "user-bubble"; bubble.textContent = message.content; article.append(bubble);
    } else {
      const header = document.createElement("div"); header.className = "assistant-heading";
      const mark = document.createElement("img"); mark.src = "/logo.svg"; mark.alt = "";
      const name = document.createElement("strong"); name.textContent = "CS336";
      const label = document.createElement("span"); label.className = "message-label"; label.textContent = modelName(message.model);
      header.append(mark, name, label); article.append(header);
      const generating = state.running?.messageId === message.id;
      const text = document.createElement("div"); text.className = "message-text" + (generating && message.content ? " streaming" : ""); text.textContent = message.content; text.dataset.text = "true"; article.append(text);
      if (generating && !message.content) {
        const loading = document.createElement("div"); loading.className = "message-loading"; loading.innerHTML = '<span class="loading-dots"><i></i><i></i><i></i></span><span>模型正在生成…</span>'; article.append(loading);
      } else if (!message.content && !message.error) {
        const empty = document.createElement("div"); empty.className = "empty-output";
        empty.textContent = message.interrupted ? "已停止生成。" : "模型已结束，未输出文本。可以缩短输入，或调整生成设置。"; article.append(empty);
      }
      if (message.error) { const error = document.createElement("p"); error.className = "generation-error"; error.textContent = message.error; article.append(error); }
      if (!generating) {
        const actions = document.createElement("div"); actions.className = "message-actions";
        if (message.content) actions.append(makeAction("copy", "复制生成内容", () => copyText(message.content)));
        if (index === chat.messages.length - 1) {
          actions.append(makeAction("retry", "重新生成", () => retry(chat.id, index)));
          if (message.content && !isQuestionModel(message.model)) {
            const more = document.createElement("button"); more.className = "continue-button"; more.textContent = "继续写"; more.addEventListener("click", () => continueStory(chat.id)); actions.append(more);
          }
        }
        const meta = document.createElement("span"); meta.className = "message-metadata";
        const reason = message.interrupted || message.meta.reason === "cancelled" ? "已停止" : message.meta.reason === "length" ? "达到生成上限" : message.error ? "生成失败" : "已自然结束";
        const seconds = typeof message.meta.seconds === "number" ? ` · ${message.meta.seconds.toFixed(1)}s` : "";
        const tokens = typeof message.meta.tokens === "number" ? ` · ${message.meta.tokens} tokens` : "";
        meta.textContent = reason + tokens + seconds; actions.append(meta); article.append(actions);
      }
    }
    list.append(article);
  });
}
function updateStreaming(message) {
  const article = [...$("messages").children].find(el => el.dataset.id === message.id);
  if (!article) return;
  article.querySelector(".message-loading")?.remove();
  const text = article.querySelector("[data-text]"); text.textContent = message.content; text.classList.add("streaming"); scrollToEnd();
}
function setBusy(busy) {
  $("send-button").hidden = busy; $("stop-button").hidden = !busy;
  $("model-select").disabled = busy || !state.ready; $("new-chat").disabled = busy;
  $("prompt-input").disabled = busy; $("stop-button").disabled = false;
  updateSendButton();
}
function updateSendButton() { $("send-button").disabled = Boolean(state.running) || !state.ready || !$("prompt-input").value.trim(); }
function autoSize() { const input = $("prompt-input"); input.style.height = "auto"; input.style.height = `${Math.min(160, Math.max(52, input.scrollHeight))}px`; }
const mobileLayout = matchMedia("(max-width:760px)");
function syncSidebarAccessibility() {
  const open = $("sidebar").classList.contains("open");
  $("sidebar").inert = mobileLayout.matches && !open;
  if (!mobileLayout.matches) { $("sidebar").classList.remove("open"); $("sidebar-scrim").hidden = true; $("menu-button").setAttribute("aria-expanded", "false"); }
}
function closeSidebar() { $("sidebar").classList.remove("open"); $("sidebar-scrim").hidden = true; $("menu-button").setAttribute("aria-expanded", "false"); syncSidebarAccessibility(); }
function selectChat(id) {
  if (state.running) { toast("请先停止当前生成。"); return; }
  state.active = id; const chat = currentChat(); if (chat && state.models.some(m => m.id === chat.model)) state.model = chat.model;
  $("model-select").value = state.model; selectModelSettings(); updateModelFacts(); renderSidebar(); renderMessages(); closeSidebar(); clearError(); scrollToEnd(true);
}
function newChat() {
  if (state.running) return;
  state.active = null; $("prompt-input").value = ""; autoSize(); clearError(); renderSidebar(); renderMessages(); closeSidebar(); $("prompt-input").focus(); updateSendButton();
}
function requestMessages(messages) {
  const result = []; let room = 28000;
  for (let i = messages.length - 1; i >= 0 && result.length < 40 && room > 0; i--) {
    const message = messages[i]; if (!message.content || message.error) continue;
    const content = message.content.slice(-room); result.unshift({role: message.role, content}); room -= content.length;
  }
  return result;
}
async function consumeLines(response, onEvent) {
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read(); buffer += decoder.decode(value, {stream: !done});
      let newline;
      while ((newline = buffer.indexOf("\n")) !== -1) { const line = buffer.slice(0, newline); buffer = buffer.slice(newline + 1); if (line.trim()) onEvent(JSON.parse(line)); }
      if (done) break;
    }
    if (buffer.trim()) onEvent(JSON.parse(buffer));
  } finally { reader.releaseLock(); }
}
async function generate(chat, message, messages) {
  clearError();
  const requestId = uid(); const controller = new AbortController();
  state.running = {chatId: chat.id, messageId: message.id, requestId, controller, stopped: false, completed: false};
  setBusy(true); renderSidebar(); renderMessages(); scrollToEnd(true);
  const running = state.running;
  try {
    const response = await fetch("/api/generate", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({...state.settings, request_id: requestId, model: message.model, messages: requestMessages(messages)}), signal: controller.signal});
    if (!response.ok) { const data = await response.json(); throw new Error(data.error || "模型暂时无法生成。"); }
    await consumeLines(response, event => {
      if (event.event === "token") { message.content += event.text; updateStreaming(message); scheduleSave(); }
      else if (event.event === "start") { message.meta.context_length = event.context_length; message.meta.prompt_tokens = event.prompt_tokens; }
      else if (event.event === "done") { Object.assign(message.meta, event); running.completed = true; }
      else if (event.event === "error") throw new Error(event.error);
    });
    if (!running.completed && !running.stopped) throw new Error("连接提前结束，可点击重新生成。");
  } catch (error) {
    if (error.name === "AbortError" || running.stopped) message.interrupted = true;
    else { message.error = error.message === "Failed to fetch" ? "本地服务未连接。请重新打开“启动聊天网页”。" : error.message; showError(message.error); }
  } finally {
    if (running.stopped) message.interrupted = true;
    state.running = null; chat.updated = Date.now(); saveChats(); setBusy(false); renderSidebar(); renderMessages(); scrollToEnd(true); $("prompt-input").focus();
  }
}
async function sendPrompt() {
  if (state.running || !state.ready) return;
  const content = $("prompt-input").value.trim(); if (!content) return;
  let chat = currentChat();
  if (!chat) { chat = {id: uid(), title: content.replace(/\s+/g, " ").slice(0, 34), model: state.model, updated: Date.now(), messages: []}; state.chats.push(chat); state.active = chat.id; }
  chat.model = state.model;
  chat.messages.push({id: uid(), role: "user", content, model: state.model, meta: {}});
  const messages = [...chat.messages]; const message = {id: uid(), role: "assistant", content: "", model: state.model, meta: {}};
  chat.messages.push(message); $("prompt-input").value = ""; autoSize(); saveChats(); await generate(chat, message, messages);
}
async function retry(chatId, index) {
  if (state.running || !state.ready) return;
  const chat = state.chats.find(c => c.id === chatId); if (!chat || index !== chat.messages.length - 1) return;
  const message = chat.messages[index]; message.content = ""; message.meta = {}; message.error = ""; message.interrupted = false;
  // Retry uses the currently selected model and an explicitly changed seed.
  message.model = state.model; chat.model = state.model;
  await generate(chat, message, chat.messages.slice(0, index));
}
async function continueStory(chatId) {
  if (state.running || !state.ready) return;
  const chat = state.chats.find(c => c.id === chatId); if (!chat) return;
  const fullText = chat.messages.filter(m => !m.error).map(m => m.content).join("");
  const message = {id: uid(), role: "assistant", content: "", model: state.model, meta: {}};
  chat.messages.push(message);
  await generate(chat, message, [{role: "user", content: fullText.slice(-26000)}]);
}
async function stopGeneration() {
  const running = state.running; if (!running) return;
  running.stopped = true; $("stop-button").disabled = true;
  running.controller.abort();
  // Cancel in the backend too, so CPU work ends even if the browser aborts.
  try { await fetch("/api/cancel", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({request_id: running.requestId}), signal: AbortSignal.timeout(4000)}); } catch { /* Abort also closes the stream. */ }
}
function updateModelFacts() {
  const model = state.models.find(m => m.id === state.model);
  $("model-facts-name").textContent = model?.name || "本地模型";
  const parameterCount = model ? `${(model.parameters / 10000).toLocaleString("zh-CN", {maximumFractionDigits: 1})} 万` : "";
  $("model-facts-detail").textContent = model ? `${model.device} 运行 · 约 ${parameterCount}参数 · ${model.context_length} tokens 上下文 · ${model.steps} 步训练` : "等待本地模型连接";
  const qa = isQuestionModel();
  const hopfield = model?.attention_type === "hopfield";
  $("welcome-title").innerHTML = qa ? "用短英文，<br class=\"mobile-break\">聊聊人工智能。" : "让一个想法，<br class=\"mobile-break\">继续生长。";
  $("welcome-description").textContent = hopfield ? model.description : qa ? "试着问一个 AI 基础问题，看看微调后的模型如何回答。" : "给它一句英文开头，看看你训练的模型如何续写。";
  $("model-note-text").textContent = hopfield ? "故事可直接输入；测试 AI 问题可点击示例，使用 User / Assistant 模板。" : qa ? "适合简短英文 AI 问题，换一种问法时表现仍可能不稳定。" : "这是小型英文续写模型，尚未训练通用问答或中文对话能力。";
  $("prompt-input").placeholder = hopfield ? "输入英文故事开头，或点击 AI 问答示例…" : qa ? "输入简短英文问题，例如 What is LoRA?" : "写下故事的开头…";
  $("mode-button").querySelector("span:last-child").textContent = qa ? "AI 短英文问答" : "自由续写";
  $("model-purpose").textContent = hopfield ? "当前模型用于 Hopfield 英文续写与 AI 文本实验。" : qa ? "当前模型用于短英文 AI 问答实验，按当前问题逐题回答。" : "当前模型用于英文故事续写实验。";
  $("history-help").textContent = qa ? "问答模型按当前问题逐题回答" : "将已有文本作为续写的上下文";
  $("use-history").disabled = qa;
  const suggestions = qa ? [
    ["What is LoRA?", "了解 LoRA", "What is LoRA?"],
    ["What does RBF stand for?", "认识 RBF", "What does RBF stand for?"],
    ["What is a tokenizer?", "学习分词", "What is a tokenizer?"],
  ] : hopfield ? [
    ["Once upon a time, there was a little girl who", "续写一篇童话", "Once upon a time…"],
    ["User: What is artificial intelligence?\nAssistant:", "试试 AI 短问答", "What is artificial intelligence?"],
    ["The little cat wanted to make a new friend, so", "写一个温暖故事", "The little cat wanted…"],
  ] : [
    ["Once upon a time, there was a little girl who", "续写一篇童话", "Once upon a time…"],
    ["One day, a little boy found a secret door in the", "开启一段冒险", "A secret door in the…"],
    ["The little cat wanted to make a new friend, so", "写一个温暖故事", "The little cat wanted…"],
  ];
  document.querySelectorAll(".suggestion").forEach((button, index) => {
    button.dataset.prompt = suggestions[index][0]; button.querySelector("strong").textContent = suggestions[index][1];
    button.querySelector("strong + span").textContent = suggestions[index][2];
  });
}
function syncSettings() {
  $("temperature").value = state.settings.temperature; $("temperature-value").textContent = state.settings.temperature.toFixed(2);
  $("top-p").value = state.settings.top_p; $("top-p-value").textContent = state.settings.top_p.toFixed(2);
  $("max-tokens").value = state.settings.max_new_tokens; $("seed").value = state.settings.seed; $("use-history").checked = state.settings.use_history;
}
function saveSettings() { try { localStorage.setItem(isQuestionModel() ? keys.qaSettings : keys.settings, JSON.stringify(state.settings)); } catch { /* In-memory preferences still work. */ } }
function openSettings() { updateModelFacts(); $("settings-dialog").showModal(); }
function exportChat() {
  const chat = currentChat(); if (!chat?.messages.length) { toast("先开始一段对话吧。"); return; }
  const text = `# ${chat.title}\n\n` + chat.messages.map(m => `## ${m.role === "user" ? "你" : modelName(m.model)}\n\n${m.content || "（未生成文本）"}`).join("\n\n");
  const link = document.createElement("a"); link.href = URL.createObjectURL(new Blob([text], {type: "text/markdown;charset=utf-8"})); link.download = `CS336-${new Date(chat.updated).toISOString().slice(0, 10)}.md`; link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000); toast("会话已导出");
}
$("composer-form").addEventListener("submit", event => { event.preventDefault(); void sendPrompt(); });
$("prompt-input").addEventListener("input", () => { autoSize(); updateSendButton(); });
$("prompt-input").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); void sendPrompt(); } });
document.addEventListener("keydown", event => { if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); newChat(); } });
$("new-chat").addEventListener("click", newChat);
$("search").addEventListener("input", renderSidebar);
$("stop-button").addEventListener("click", () => void stopGeneration());
$("theme-button").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
$("settings-button").addEventListener("click", openSettings); $("mode-button").addEventListener("click", openSettings);
$("settings-close").addEventListener("click", () => $("settings-dialog").close());
$("settings-dialog").addEventListener("click", event => { if (event.target === $("settings-dialog") && event.clientX < $("settings-dialog").getBoundingClientRect().left) $("settings-dialog").close(); });
$("export-button").addEventListener("click", exportChat); $("error-close").addEventListener("click", clearError);
$("model-select").addEventListener("change", event => { state.model = event.target.value; if (currentChat()) { currentChat().model = state.model; saveChats(); } selectModelSettings(); updateModelFacts(); toast(`已切换到 ${modelName(state.model)}`); });
$("menu-button").addEventListener("click", () => { const open = $("sidebar").classList.toggle("open"); $("sidebar-scrim").hidden = !open; $("menu-button").setAttribute("aria-expanded", String(open)); syncSidebarAccessibility(); if (open) $("search").focus(); });
$("sidebar-scrim").addEventListener("click", closeSidebar);
mobileLayout.addEventListener("change", syncSidebarAccessibility);
document.addEventListener("keydown", event => { if (event.key === "Escape" && $("sidebar").classList.contains("open")) { closeSidebar(); $("menu-button").focus(); } });
syncSidebarAccessibility();
document.querySelectorAll("[data-prompt]").forEach(button => button.addEventListener("click", () => { $("prompt-input").value = button.dataset.prompt; autoSize(); updateSendButton(); $("prompt-input").focus(); }));
for (const [id, name] of [["temperature", "temperature"], ["top-p", "top_p"]]) $(id).addEventListener("input", event => { state.settings[name] = Number(event.target.value); $(id + "-value").textContent = state.settings[name].toFixed(2); saveSettings(); });
for (const [id, name, max] of [["max-tokens", "max_new_tokens", 2048], ["seed", "seed", 4294967295]]) {
  const min = name === "seed" ? 0 : 1;
  $(id).addEventListener("input", event => { const n = event.target.valueAsNumber; if (Number.isInteger(n) && n >= min && n <= max) { state.settings[name] = n; saveSettings(); } });
  $(id).addEventListener("change", event => { const n = event.target.valueAsNumber; state.settings[name] = Number.isFinite(n) ? Math.min(max, Math.max(min, Math.round(n))) : modelDefaults()[name]; syncSettings(); saveSettings(); });
}
$("use-history").addEventListener("change", event => { state.settings.use_history = event.target.checked; saveSettings(); });
$("random-seed").addEventListener("click", () => { state.settings.seed = crypto.getRandomValues(new Uint32Array(1))[0]; syncSettings(); saveSettings(); });
$("reset-settings").addEventListener("click", () => { state.settings = {...modelDefaults()}; syncSettings(); saveSettings(); toast("已恢复默认设置"); });
$("new-chat").querySelector(".shortcut").textContent = navigator.platform.includes("Mac") ? "⌘ K" : "Ctrl K";
syncSettings(); renderSidebar(); renderMessages(); updateSendButton();

async function connect() {
  try {
    const response = await fetch("/api/models"); if (!response.ok) throw new Error("本地服务无法连接");
    const data = await response.json(); if (!data.models?.length) throw new Error("还没有找到已训练的模型");
    state.models = data.models; state.model = data.default_model; state.ready = true;
    $("model-select").replaceChildren(...data.models.map(model => { const option = document.createElement("option"); option.value = model.id; option.textContent = model.name; return option; }));
    $("model-select").value = state.model; $("model-select").disabled = false;
    $("connection-text").textContent = "已连接 · CPU 运行"; $("status-dot").classList.remove("offline");
    selectModelSettings(); updateModelFacts(); updateSendButton(); renderSidebar();
  } catch (error) { $("connection-text").textContent = "服务未连接"; $("status-dot").classList.add("offline"); showError(error.message); }
}
void connect();
