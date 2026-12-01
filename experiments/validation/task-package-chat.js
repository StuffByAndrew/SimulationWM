// throw-package.py conversation page: the full model conversation of one run (runs/RUN_ID/chat.js), rendered as in the report's run.js.
"use strict";
const RUN = new URLSearchParams(location.search).get("run"), $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const minute = t => (t / 60).toFixed(1);
const LONG = 1500;  // characters; longer text parts start collapsed
const textBlock = s => s.length > LONG
  ? `<details class="long"><summary><span class="pre">${esc(s.slice(0, 400))}</span> <i>… ${s.length.toLocaleString()} characters, click to expand</i></summary><div class="pre">${esc(s)}</div></details>`
  : `<div class="pre">${esc(s)}</div>`;

function parts(content, img) {  // message content: a string, or text/image_url parts
  if (typeof content === "string") return textBlock(content);
  return content.map(p => p.type === "text" ? textBlock(p.text) : p.type === "image_url" ? `<img class="obs" loading="lazy" src="${img}${p.image_url.url}" alt="image given to the model">`
    : `<div class="pre">${esc(JSON.stringify(p))}</div>`).join("");
}

function toolCall(c) {
  let args;
  try { args = JSON.parse(c.arguments); } catch {  // the model's own malformed arguments are data: show them as sent
    return `<div class="call"><span class="role tool">${esc(c.name)} (arguments are not valid JSON)</span>${textBlock(c.arguments)}</div>`;
  }
  const body = c.name === "bash" ? `<div class="pre code">${esc(args.command)}</div>` + (Object.keys(args).length > 1 ? `<div class="small muted">${esc(JSON.stringify({ ...args, command: undefined }))}</div>` : "")
    : textBlock(JSON.stringify(args, null, 1));
  return `<div class="call"><span class="role tool">${esc(c.name)}</span>${body}</div>`;
}

const mark = m => m.kind === "termination" ? `<div class="mark">min ${minute(m.t)} · run ended (${esc(m.reason)}) after ${m.submissions} submissions</div>`
  : `<div class="mark">min ${minute(m.t)} · submission ${m.submission} (${esc(m.status)})</div>`;

function render() {
  const C = window.CHAT, img = `runs/${RUN}/`, toolName = {};
  if (C.run !== RUN) throw new Error(`conversation file is for ${C.run}, not ${RUN}`);
  const nimg = C.turns.reduce((a, t) => a + t.new.reduce((b, m) => b + (Array.isArray(m.content) ? m.content.filter(p => p.type === "image_url").length : 0), 0), 0);
  $("chatctl").innerHTML = `<span>${C.turns.length} model calls · ${nimg} images given to the model</span>` +
    `<label><input type="checkbox" id="tog-tool" checked> tool results</label><label><input type="checkbox" id="tog-img" checked> images</label>`;
  const marks = [...C.marks], out = [];
  C.turns.forEach((turn, i) => {
    while (marks.length && marks[0].t <= turn.t) out.push(mark(marks.shift()));
    let h = `<div class="turn"><div class="turnhead">model call ${i + 1} · min ${minute(turn.t)} · ${turn.context} messages in context` +
      (turn.compaction ? ` · <b>context-summary request</b>: the harness keeps only the reply's text, replaces older turns with it, and runs none of its tool calls` : "") + `</div>`;
    for (const msg of turn.new) {
      const who = msg.role === "tool" ? `result of ${esc(toolName[msg.tool_call_id] || "tool")}` : msg.role;
      h += `<div class="msg ${msg.role}"><span class="role ${msg.role}">${who}</span>${parts(msg.content, img)}</div>`;
    }
    const r = turn.reply;
    if (!r) h += `<div class="msg assistant"><span class="role assistant">model</span><i class="muted">no reply recorded (the run ended during this call)</i></div>`;
    else {
      (r.tool_calls || []).forEach(c => { toolName[c.id] = c.name; });
      const extra = Object.keys(r).filter(k => !["t", "content", "tool_calls", "usage"].includes(k));
      h += `<div class="msg assistant"><span class="role assistant">model · min ${minute(r.t)}</span>${r.content ? textBlock(r.content) : ""}` +
        extra.map(k => `<details><summary>provider-returned ${esc(k)}</summary>${textBlock(typeof r[k] === "string" ? r[k] : JSON.stringify(r[k], null, 1))}</details>`).join("") +
        (r.tool_calls || []).map(toolCall).join("") + "</div>";
    }
    out.push(h + "</div>");
  });
  marks.forEach(m => out.push(mark(m)));
  $("chat").innerHTML = out.join("");
  const tog = (id, cls) => { $(id).onchange = e => document.body.classList.toggle(cls, !e.target.checked); };
  tog("tog-tool", "hide-tool"); tog("tog-img", "hide-img");
}

if (!(RUN in window.NAMES)) { document.body.innerHTML = `<main><p>Unknown run <code>${esc(RUN)}</code>. <a href="index.html">Back</a></p></main>`; throw new Error("unknown run " + RUN); }
const [NAME, MODEL] = window.NAMES[RUN];
document.title = `${NAME} · conversation`;
$("title").textContent = NAME;
$("subtitle").innerHTML = `Run <code>${esc(RUN)}</code> · <code>${esc(MODEL)}</code> · strict sandbox`;
const script = document.createElement("script");
script.src = `runs/${RUN}/chat.js`;
script.onload = render;
script.onerror = () => { $("chat").innerHTML = `<p>Conversation file <code>runs/${esc(RUN)}/chat.js</code> is missing from this copy.</p>`; };
document.body.appendChild(script);
