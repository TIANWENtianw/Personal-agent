"use strict";

const byId = id => document.getElementById(id);
const layout = byId("layout");
const scroll = byId("chat-scroll");
const messages = byId("messages");
const promptBox = byId("prompt");
const compact = matchMedia("(max-width: 1060px)");
const narrow = matchMedia("(max-width: 690px)");
const state = {current: null, rows: [], directory: "", run: null, loading: false,
               files: 0, rowsVersion: 0};

const markdown = window.markdownit({
  html: false,
  linkify: true,
  breaks: true,
  highlight: (source, language) => {
    if (!language || !window.hljs?.getLanguage(language)) return "";
    return window.hljs.highlight(source, {language, ignoreIllegals: true}).value;
  }
}).disable("image");
markdown.validateLink = value => /^(https?:\/\/|mailto:|#)/i.test(value);
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
  tokens[index].attrSet("rel", "noopener noreferrer");
  if (!tokens[index].attrGet("href").startsWith("#")) tokens[index].attrSet("target", "_blank");
  return renderer.renderToken(tokens, index, options);
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}

function button(label, style, handler) {
  const node = element("button", style, label);
  node.type = "button";
  node.addEventListener("click", handler);
  return node;
}

let toastTimer;
function toast(text, error = false) {
  const node = byId("toast");
  node.textContent = text;
  node.classList.toggle("error", error);
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 4200);
}

function showLogin() {
  if (!byId("login-dialog").open) byId("login-dialog").showModal();
}

async function responseFor(path, settings = {}, auth = true) {
  const response = await fetch(path, settings);
  if (response.ok) return response;
  let detail;
  try { detail = (await response.json()).detail; } catch {}
  if (response.status === 401 && auth) showLogin();
  throw new Error(typeof detail === "string" ? detail : "请求失败（HTTP " + response.status + "）");
}

async function request(path, {json, ...options} = {}, auth = true) {
  if (json !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(json);
  }
  const response = await responseFor(path, options, auth);
  return response.status === 204 ? null : response.json();
}

function base(id = state.current) {
  return "/api/conversations/" + encodeURIComponent(id);
}

function bottom(force = false) {
  if (force || scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 180) {
    scroll.scrollTop = scroll.scrollHeight;
  }
}

function reflectConversation() {
  const row = state.rows.find(item => item.id === state.current);
  const busy = Boolean(state.run || state.loading);
  byId("conversation-title").textContent = row?.title || "新对话";
  byId("chat-menu").hidden = !row || busy;
  byId("new-chat").disabled = busy;
  byId("send").disabled = state.loading;
  const list = byId("conversations");
  list.replaceChildren();
  if (!state.rows.length) list.append(element("p", "sidebar-empty", "还没有对话"));
  for (const item of state.rows) {
    const active = item.id === state.current;
    const entry = button("", "chat-link" + (active ? " active" : ""), () =>
      selectConversation(item.id).catch(error => toast(error.message, true)));
    entry.append(icon("chat"), element("span", "", item.title));
    if (active) entry.setAttribute("aria-current", "true");
    entry.disabled = busy;
    list.append(entry);
  }
}

async function refreshConversations() {
  const version = ++state.rowsVersion;
  const rows = await request("/api/conversations");
  if (version !== state.rowsVersion) return;
  state.rows = rows;
  reflectConversation();
}

function makeMessage(role, content = "") {
  const article = element("article", "message " + role);
  const body = element("div", "body");
  if (role === "assistant") {
    const mark = element("span", "brand-mark");
    mark.append(icon("spark"));
    article.append(mark);
    body.innerHTML = markdown.render(content);
    article.setAttribute("aria-label", "助手");
  } else {
    body.textContent = content;
    article.setAttribute("aria-label", "你的消息");
  }
  article.append(body);
  messages.append(article);
  return {article, body, content};
}

function formatArguments(args) {
  if (typeof args !== "string") return JSON.stringify(args, null, 2);
  try { return JSON.stringify(JSON.parse(args), null, 2); }
  catch { return args; }
}

function makeTool(name, args) {
  const card = element("details", "tool-card");
  const header = element("summary");
  const stage = element("span", "tool-state", "执行中");
  header.append(icon("tool"), element("span", "", name), stage, icon("chevron"));
  const result = element("pre", "", "");
  result.hidden = true;
  const approval = element("div", "approval");
  approval.hidden = true;
  card.append(header, element("pre", "", formatArguments(args)), result, approval);
  messages.append(card);
  return {card, stage, approval, result};
}

function populateTool(tool, text, status) {
  if (!tool) return;
  tool.settled = true;
  tool.result.textContent = text;
  tool.result.hidden = false;
  tool.stage.textContent = {ok: "已完成", error: "失败", skipped: "已跳过"}[status] || "已返回";
  tool.approval.hidden = true;
}

function showHistory(rows) {
  const tools = new Map();
  messages.replaceChildren();
  byId("welcome").hidden = rows.length > 0;
  for (const row of rows) {
    if (row.role === "assistant" || row.role === "user") {
      if (row.content) makeMessage(row.role, row.content);
      for (const call of row.tool_calls || []) {
        tools.set(call.id, makeTool(call.function.name, call.function.arguments));
      }
    } else if (row.role === "tool") {
      populateTool(tools.get(row.tool_call_id), row.content);
    }
  }
  bottom(true);
}

function displayUsage(total, turn, telemetry) {
  const format = value => Number(value || 0).toLocaleString();
  const target = byId("usage");
  const estimated = total?.estimated_calls ? "（含估算）" : "";
  target.textContent = "本轮 " + format(turn?.total) + " · 累计 " + format(total?.total) + " Token" + estimated;
  target.title = "累计输入 " + format(total?.prompt) + " · 累计输出 " + format(total?.completion);
  if (telemetry) {
    target.textContent += " · " + format(telemetry.wall_ms) + " ms";
    target.title += " · 工具 " + format(telemetry.tool_ms) + " ms";
    if (telemetry.cached_prompt_tokens > 0) {
      target.title += " · 本轮缓存命中 " + format(telemetry.cached_prompt_tokens) + " Token";
    }
  }
}

async function refreshUsage() {
  const data = await request("/api/usage");
  displayUsage(data.total);
}

function sidebar(open) {
  layout.classList.toggle("sidebar-visible", open);
  byId("toggle-sidebar").setAttribute("aria-expanded", String(open));
}

async function selectConversation(id) {
  if (state.run || state.loading) return;
  state.loading = true;
  reflectConversation();
  try {
    const rows = id ? await request(base(id) + "/messages") : [];
    state.current = id;
    showHistory(rows);
    sidebar(false);
    promptBox.focus();
  } finally {
    state.loading = false;
    reflectConversation();
  }
}

async function newConversation(title = "新对话") {
  const row = await request("/api/conversations", {method: "POST", json: {title}});
  ++state.rowsVersion;
  state.rows.unshift(row);
  state.current = row.id;
  reflectConversation();
  return row.id;
}

function currentChatTitle(id) {
  return state.rows.find(item => item.id === id)?.title;
}

function actionDialog({title, description, value, submit = "确认"}) {
  const dialog = byId("action-dialog");
  const input = byId("action-value");
  const hasValue = value !== undefined;
  byId("action-title").textContent = title;
  const notice = byId("action-description");
  notice.hidden = !description;
  notice.textContent = description || "";
  input.hidden = !hasValue;
  input.required = hasValue;
  input.value = value || "";
  byId("action-submit").textContent = submit;
  dialog.returnValue = "";
  dialog.showModal();
  if (hasValue) input.select();
  return new Promise(resolve => dialog.addEventListener("close", () => {
    resolve(dialog.returnValue === "ok" ? (hasValue ? input.value.trim() : true) : null);
  }, {once: true}));
}

async function* streamFrames(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = "message";
        const data = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trimStart();
          if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        if (data.length) yield [event, JSON.parse(data.join("\n"))];
      }
      if (done) break;
    }
  } finally {
    try { await reader.cancel(); } catch {}
    reader.releaseLock();
  }
}

function addApproval(run, data) {
  const tool = run.tools.get(data.call_id);
  if (!tool) return;
  tool.stage.textContent = "等待确认";
  tool.card.open = true;
  tool.approval.hidden = false;
  tool.approval.replaceChildren(element("p", "", "是否允许执行此操作？"));
  const decide = async approved => {
    for (const item of tool.approval.querySelectorAll("button")) item.disabled = true;
    try {
      await request(base(run.id) + "/approvals/" + data.approval_id, {
        method: "POST", json: {approved}
      });
      if (!tool.settled) tool.stage.textContent = approved ? "已批准" : "已拒绝";
      tool.approval.hidden = true;
    } catch (error) {
      toast(error.message, true);
    }
  };
  tool.approval.append(button("批准", "primary", () => decide(true)),
                       button("拒绝", "secondary", () => decide(false)));
}

function renderStream(run, kind, data) {
  switch (kind) {
    case "delta": {
      run.indicator.hidden = true;
      if (!run.reply) run.reply = makeMessage("assistant");
      const reply = run.reply;
      reply.content += data.text;
      if (!reply.scheduled) {
        reply.scheduled = requestAnimationFrame(() => {
          reply.scheduled = null;
          const following = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 180;
          reply.body.innerHTML = markdown.render(reply.content);
          if (following) bottom(true);
        });
      }
      break;
    }
    case "reset":
      run.reply?.article.remove();
      run.reply = null;
      run.indicator.textContent = "模型正在重试…";
      run.indicator.hidden = false;
      messages.append(run.indicator);
      break;
    case "tool_call":
      run.indicator.hidden = true;
      run.tools.set(data.call_id, makeTool(data.name, data.arguments));
      bottom(true);
      break;
    case "tool_result":
      populateTool(run.tools.get(data.call_id), data.result, data.status);
      break;
    case "approval_required":
      addApproval(run, data);
      bottom(true);
      break;
    case "step_end":
      run.reply = null;
      run.indicator.textContent = "正在整理工具结果…";
      run.indicator.hidden = false;
      messages.append(run.indicator);
      break;
    case "error":
      run.indicator.hidden = true;
      run.error = true;
      messages.append(element("p", "run-error", data.message));
      bottom(true);
      break;
    case "done":
      run.finished = true;
      displayUsage(data.total, data.usage, data.telemetry);
      break;
  }
}

function resizePrompt() {
  promptBox.style.height = "0px";
  promptBox.style.height = Math.min(180, promptBox.scrollHeight + 2) + "px";
}

async function send(event) {
  event.preventDefault();
  const text = promptBox.value.trim();
  if (!text || state.run || state.loading) return;
  const run = {controller: new AbortController(), tools: new Map()};
  state.run = run;
  reflectConversation();
  byId("send").hidden = true;
  byId("stop-run").hidden = false;
  try {
    if (!state.current) await newConversation();
    run.id = state.current;
    if (currentChatTitle(run.id) === "新对话" && !messages.children.length) {
      await request(base(run.id), {method: "PATCH",
        json: {title: Array.from(text.split(/\r?\n/)[0]).slice(0, 46).join("")}});
    }
    const response = await responseFor(base(run.id) + "/stream", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: text}), signal: run.controller.signal
    });
    byId("welcome").hidden = true;
    makeMessage("user", text);
    promptBox.value = "";
    resizePrompt();
    run.indicator = element("p", "typing", "正在生成…");
    messages.append(run.indicator);
    bottom(true);
    for await (const [kind, data] of streamFrames(response)) renderStream(run, kind, data);
    if (!run.finished && !run.error) throw new Error("连接中断，可在历史中查看已完成的步骤。");
  } catch (error) {
    toast(run.controller.signal.aborted ? "已停止生成。" : error.message, !run.controller.signal.aborted);
    if (run.id && run.indicator) {
      try { showHistory(await request(base(run.id) + "/messages")); } catch {}
    }
  } finally {
    run.indicator?.remove();
    for (const tool of run.tools.values()) {
      if (!tool.approval.hidden) populateTool(tool, "对话已结束。", "skipped");
    }
    state.run = null;
    byId("send").hidden = false;
    byId("stop-run").hidden = true;
    reflectConversation();
    Promise.allSettled([refreshConversations(), loadFiles()]);
    promptBox.focus();
  }
}

function sizeLabel(size) {
  if (size < 1024) return size + " B";
  if (size < 1048576) return (size / 1024).toFixed(1) + " KB";
  return (size / 1048576).toFixed(1) + " MB";
}

async function loadFiles(directory = state.directory) {
  const version = ++state.files;
  const rows = await request("/api/files?directory=" + encodeURIComponent(directory));
  if (version !== state.files) return;
  state.directory = directory;
  byId("file-path").textContent = directory || "全部文件";
  byId("up-files").hidden = !directory;
  const list = byId("files");
  list.replaceChildren();
  if (!rows.length) list.append(element("div", "files-empty", "这个目录还没有文件"));
  for (const item of rows) {
    const name = item.path.split("/").at(-1);
    const row = item.directory ? button("", "file-row", () =>
      loadFiles(item.path).catch(error => toast(error.message, true))) : element("a", "file-row");
    if (!item.directory) {
      row.href = "/api/files/download?path=" + encodeURIComponent(item.path);
      row.download = name;
      row.title = "下载 " + name;
    }
    row.append(icon(item.directory ? "folder" : "file"), element("span", "", name),
               item.directory ? icon("right") : element("small", "", sizeLabel(item.size)));
    list.append(row);
  }
}

function revealFiles(open) {
  layout.classList.toggle("files-visible", compact.matches && open);
  layout.classList.toggle("files-hidden", !compact.matches && !open);
  byId("toggle-files").setAttribute("aria-expanded", String(open));
  if (open && compact.matches) sidebar(false);
}

async function uploadFiles(files) {
  if (!files.length) return;
  const directory = state.directory;
  let uploaded = 0;
  for (const file of files) {
    const path = directory ? directory + "/" + file.name : file.name;
    try {
      await request("/api/files?path=" + encodeURIComponent(path), {
        method: "POST", body: file, headers: {"Content-Type": "application/octet-stream"}
      });
      uploaded += 1;
    } catch (error) {
      toast(file.name + " · " + error.message, true);
    }
  }
  await loadFiles();
  if (uploaded === files.length) toast("已上传 " + uploaded + " 个文件");
}

async function refreshMemories() {
  const rows = await request("/api/memories");
  const list = byId("memory-list");
  list.replaceChildren();
  if (!rows.length) list.append(element("p", "muted", "还没有记忆"));
  for (const row of rows) {
    const card = element("article", "memory-row");
    const heading = element("div");
    const key = button(row.key, "secondary", () => {
      byId("memory-key").value = row.key;
      byId("memory-value").value = row.value;
      byId("memory-value").focus();
    });
    key.title = "编辑此条记忆";
    const remove = button("删除", "secondary danger", async () => {
      try {
        if (await actionDialog({title: "删除记忆", description: row.key, submit: "删除"})) {
          await request("/api/memories?key=" + encodeURIComponent(row.key), {method: "DELETE"});
          await refreshMemories();
        }
      } catch (error) {
        toast(error.message, true);
      }
    });
    heading.append(key, remove);
    card.append(heading, element("p", "", row.value));
    list.append(card);
  }
}

async function boot() {
  const status = await request("/api/status");
  byId("model").lastElementChild.textContent = status.model;
  byId("session-label").textContent = status.auth_mode === "local" ? "本地模式" : "多账号模式";
  if (status.demo_examples) {
    byId("session-label").textContent = "离线演示 · 模拟模型";
    byId("welcome").querySelector("p").textContent = "选择示例并发送，可查看实际工具结果和审批。";
    document.querySelectorAll("[data-prompt]").forEach((suggestion, index) => {
      const example = status.demo_examples[index];
      suggestion.dataset.prompt = example.prompt;
      suggestion.querySelector("strong").textContent = example.title;
      suggestion.querySelector("small").textContent = example.description;
    });
  }
  byId("logout").hidden = status.auth_mode === "local";
  byId("dropzone").title = "单个文件上限 " + sizeLabel(status.workspace_max_bytes);
  if (!status.authenticated) return showLogin();
  await Promise.all([refreshConversations(), loadFiles(""), refreshUsage()]);
  await selectConversation(state.rows[0]?.id || null);
}

function on(id, event, handler) {
  byId(id).addEventListener(event, async detail => {
    try { await handler(detail); } catch (error) { toast(error.message, true); }
  });
}

on("new-chat", "click", async () => {
  if (state.run || state.loading) return;
  state.loading = true;
  reflectConversation();
  try {
    await newConversation();
    showHistory([]);
    sidebar(false);
    promptBox.focus();
  } finally {
    state.loading = false;
    reflectConversation();
  }
});
on("rename-chat", "click", async () => {
  const id = state.current;
  byId("chat-menu").open = false;
  const title = await actionDialog({title: "重命名对话", value: currentChatTitle(id), submit: "保存"});
  if (title) {
    await request(base(id), {method: "PATCH", json: {title}});
    await refreshConversations();
  }
});
on("delete-chat", "click", async () => {
  const id = state.current;
  byId("chat-menu").open = false;
  if (await actionDialog({title: "删除对话", description: currentChatTitle(id), submit: "删除"})) {
    await request(base(id), {method: "DELETE"});
    await refreshConversations();
    await selectConversation(state.rows[0]?.id || null);
  }
});
on("toggle-sidebar", "click", () => sidebar(!layout.classList.contains("sidebar-visible")));
on("toggle-files", "click", () => revealFiles(byId("toggle-files").getAttribute("aria-expanded") !== "true"));
on("close-files", "click", () => revealFiles(false));
on("drawer-mask", "click", () => { sidebar(false); if (compact.matches) revealFiles(false); });
on("refresh-files", "click", () => loadFiles());
on("up-files", "click", () => loadFiles(state.directory.split("/").slice(0, -1).join("/")));
on("dropzone", "click", () => byId("file-input").click());
on("file-input", "change", event => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  return uploadFiles(files);
});
for (const name of ["dragenter", "dragover", "dragleave", "drop"]) {
  on("dropzone", name, event => {
    event.preventDefault();
    byId("dropzone").classList.toggle("dragging", name === "dragenter" || name === "dragover");
    if (name === "drop") return uploadFiles(Array.from(event.dataTransfer.files));
  });
}
on("composer", "submit", send);
on("stop-run", "click", () => state.run?.controller.abort());
on("prompt", "input", resizePrompt);
on("prompt", "keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
for (const suggestion of document.querySelectorAll("[data-prompt]")) {
  suggestion.addEventListener("click", () => {
    promptBox.value = suggestion.dataset.prompt;
    resizePrompt();
    promptBox.focus();
  });
}
on("memories", "click", async () => {
  await refreshMemories();
  byId("memory-dialog").showModal();
  if (narrow.matches) sidebar(false);
});
on("memory-form", "submit", async event => {
  event.preventDefault();
  await request("/api/memories", {method: "PUT",
    json: {key: byId("memory-key").value, value: byId("memory-value").value}});
  event.target.reset();
  await refreshMemories();
});
for (const node of document.querySelectorAll("[data-close]")) {
  node.addEventListener("click", () => byId(node.dataset.close).close());
}
on("login-dialog", "cancel", event => event.preventDefault());
on("login-form", "submit", async event => {
  event.preventDefault();
  const failure = byId("login-error");
  failure.hidden = true;
  try {
    await request("/api/auth/login", {method: "POST",
      json: {username: byId("username").value, password: byId("password").value}}, false);
    event.target.reset();
    byId("login-dialog").close();
    await boot();
  } catch (error) {
    failure.textContent = error.message;
    failure.hidden = false;
  }
});
on("logout", "click", async () => {
  if (state.run) state.run.controller.abort();
  await request("/api/auth/logout", {method: "POST"});
  location.reload();
});
compact.addEventListener("change", () => revealFiles(!compact.matches));
narrow.addEventListener("change", () => sidebar(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !document.querySelector("dialog[open]")) {
    sidebar(false);
    if (compact.matches) revealFiles(false);
  }
});
revealFiles(!compact.matches);
boot().catch(error => toast(error.message, true));
