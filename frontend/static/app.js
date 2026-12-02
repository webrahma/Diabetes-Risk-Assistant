// API base: same origin by default; use ?api=http://localhost:8000 when served separately.
const API = (new URLSearchParams(location.search).get("api") || "").replace(/\/$/, "");
const $ = (id) => document.getElementById(id);
const box = $("messages"), input = $("input"), send = $("send");

// Escape first, then apply a tiny markdown subset (headings, bold, code, bullets).
function md(text) {
  const esc = String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
  let html = "", list = false;
  for (const line of esc.split("\n")) {
    const li = line.match(/^\s*[-*•]\s+(.*)/) || line.match(/^\s*\d+[.)]\s+(.*)/);
    if (li) { if (!list) { html += "<ul>"; list = true; } html += `<li>${inline(li[1])}</li>`; continue; }
    if (list) { html += "</ul>"; list = false; }
    const h = line.match(/^#{1,4}\s+(.*)/);
    if (h) html += `<p><b>${inline(h[1])}</b></p>`;
    else if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  return html + (list ? "</ul>" : "");
}

function addMsg(role, content, { error = false, meta = null, html = false } = {}) {
  const el = document.createElement("div");
  el.className = `msg ${role}${error ? " error" : ""}`;
  const b = document.createElement("div");
  b.className = "bubble";
  if (role === "assistant" && !html) b.innerHTML = md(content); else b.textContent = content;
  el.appendChild(b);
  if (meta) el.appendChild(renderMeta(meta));
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

function renderMeta(data) {
  const logs = data.iteration_logs || [];
  const tools = [...new Set(logs.map((l) => l.selected_action).filter(Boolean))];
  const m = document.createElement("div");
  m.className = "meta";
  m.append(`Iterations: ${data.iterations_used ?? 0} · Tools: `);
  if (!tools.length) m.append("none");
  tools.forEach((t) => { const s = document.createElement("span"); s.className = "tag"; s.textContent = t; m.appendChild(s); });
  if (logs.length) {
    const d = document.createElement("details"), sm = document.createElement("summary"), pre = document.createElement("pre");
    sm.textContent = "Tool details";
    pre.textContent = JSON.stringify(logs, null, 2);
    d.append(sm, pre); m.appendChild(d);
  }
  const note = document.createElement("div");
  note.textContent = "For educational risk assessment only, not medical diagnosis.";
  m.appendChild(note);
  return m;
}

async function ask(message) {
  message = message.trim();
  if (!message || send.disabled) return;
  addMsg("user", message);
  send.disabled = true;
  const typing = addMsg("assistant", "Thinking...", { html: true });
  typing.classList.add("typing");
  try {
    const res = await fetch(`${API}/chat`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message }),
    });
    const data = await res.json().catch(() => ({}));
    typing.remove();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
    addMsg("assistant", data.reply || "(empty reply)", { meta: data });
  } catch (e) {
    typing.remove();
    addMsg("assistant", `Error: ${e.message}`, { error: true, html: true });
  } finally {
    send.disabled = false; input.focus();
  }
}

$("composer").addEventListener("submit", (e) => { e.preventDefault(); const v = input.value; input.value = ""; ask(v); });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); } });
$("chips").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") ask(e.target.textContent); });
$("metrics").addEventListener("submit", (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  let q = `My age is ${f.get("age")}, my glucose is ${f.get("glucose")} mg/dL and my BMI is ${f.get("bmi")}.`;
  if (f.get("bp")) q += ` My blood pressure is ${f.get("bp")}.`;
  ask(q + " What is my diabetes risk?");
});

async function checkHealth() {
  const el = $("health");
  try {
    const r = await fetch(`${API}/health`, { cache: "no-store" });
    const d = await r.json();
    if (!r.ok || d.status !== "ok") throw new Error();
    el.className = "health ok"; el.lastChild.textContent = d.ollama_model ? `online · ${d.ollama_model}` : "online";
  } catch { el.className = "health down"; el.lastChild.textContent = "offline"; }
}
checkHealth(); setInterval(checkHealth, 15000);
