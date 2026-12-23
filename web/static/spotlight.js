// The sign-off screen. web/spotlight.py decides what is said about a payment; this file draws it and saves what
// the person chooses. Statement and email text only ever goes in as text, never as HTML.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };

  // The results page only switches between its two views.
  document.querySelectorAll(".switch").forEach((b) => b.addEventListener("click", () => {
    document.body.classList.toggle("show-agent", b.dataset.view === "agent");
    document.body.classList.toggle("show-rules", b.dataset.view === "rules");
    document.querySelectorAll(".switch").forEach((x) => x.setAttribute("aria-pressed", x === b));
  }));
  if (!$("data")) return;

  const D = JSON.parse($("data").textContent), pay = D.payments;
  const colours = Object.fromEntries(D.categories.map((c) => [c.uid, c.colours]));
  const month = D.title.replace(/ statements$/, "");
  let at = 0, view = "one", chosen = null, picking = false, last = null, busy = false, message = "", signed = null;
  let skipped = new Set();
  const before = D.runs.length > 0 && D.runs.every((r) => r.signed);

  const decided = (p) => p.decision !== "pending";
  const open = () => pay.filter((p) => p.state === "ask" && !decided(p));
  // The surest suggestions come first: they take a second each, and the hard ones come with less left to do.
  const queue = () => open().sort((a, b) => a.rank - b.rank);
  const catOf = (p) => (p === pay[at] && chosen) || p.category;
  const colourOf = (c) => (!c ? D.blank : c.uid ? colours[c.uid] || D.blank : D.transfer);
  const approved = (p) => (p.state === "ask" ? "Checked by you" : "Approved by you");
  const plural = (n, one, many) => n + " " + (n === 1 ? one : many);

  // ---- saving ----
  async function post(url, run, decisions) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run, decisions }) });
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    return j;
  }
  const entry = (p, decision = p.decision) => ({ decision, category_uid: p.category ? p.category.uid : "",
    category: p.category ? p.category.name : "", feedback_flags: p.flags, comment: p.note });
  const save = (p) => post("/save", p.run, { [p.id]: entry(p) });

  async function decide(p, decision, category) {
    if (busy) return;
    const before = { decision: p.decision, category: p.category, sure: p.sure };
    busy = true;
    Object.assign(p, { decision, category: category || p.category, sure: decision === "approved" ? approved(p) : "Left out by you" });
    try {
      await save(p);
      last = { p, before };
      message = decision === "approved" ? "Filed as " + p.category.name + "." : "Left out.";
      busy = false;
      p.state === "ask" ? toNext() : step(1);
    } catch (e) {
      Object.assign(p, before);
      busy = false;
      message = "That was not saved: " + e.message;
      draw();
    }
  }
  async function undo() {
    if (!last || busy) return;
    const { p, before } = last;
    Object.assign(p, before);
    last = null;
    try { await save(p); message = ""; } catch (e) { message = "That was not undone: " + e.message; }
    show(pay.indexOf(p));
  }

  // ---- moving ----
  function show(i) {
    at = (i + pay.length) % pay.length;
    view = "one"; chosen = null; picking = false; signed = null;
    draw(true);
  }
  const step = (n) => show(at + n);
  function toNext() {
    let q = queue();
    if (!q.length) return showAll();
    if (q.every((p) => skipped.has(p.id))) skipped = new Set();
    q = q.filter((p) => !skipped.has(p.id));
    show(pay.indexOf(q[0]));
  }
  function showAll() { view = "all"; chosen = null; picking = false; draw(true); }

  // ---- drawing ----
  function field([bg, ink]) {
    document.body.style.setProperty("--field", bg);
    document.body.style.setProperty("--ink", ink);
  }
  function marked(node, pieces) {
    node.replaceChildren(...pieces.filter(([t]) => t).map(([t, on]) => (on ? el("mark", t) : document.createTextNode(t))));
  }
  function drawOne() {
    const p = pay[at], c = catOf(p), ask = p.state === "ask", fixed = p.state === "logged";
    field(colourOf(c));
    $("date").textContent = p.date + (p.account ? ", " + p.account : "") + (p.incoming ? ", money in" : "");
    $("amount").replaceChildren(el("span", p.amount[0], "sign"), p.amount.slice(1));
    $("amount").style.setProperty("--n", Math.max(p.amount.length, 5));
    marked($("line"), [[p.line[0]], [p.line[1], true], [p.line[2]]]);
    $("category").textContent = c ? c.name : "No idea";
    $("category").style.setProperty("--c", Math.max(...(c ? c.name : "No idea").split(/\s+/).map((w) => w.length), 6));
    $("sure").textContent = chosen ? "Your choice" : p.sure;

    $("why").textContent = p.title;
    $("why").className = p.title.length > 95 ? "long" : "";
    $("notes").replaceChildren(...p.notes.map((t) => el("p", t)));
    $("mail").replaceChildren();
    if (p.mail) {
      const who = el("div", null, "who"), body = el("div");
      who.append(el("strong", p.mail.from), el("span", p.mail.when));
      marked(body, p.mail.body);
      $("mail").append(who, el("div", p.mail.subject, "subject"), body);
    }
    $("proof").replaceChildren(...p.proof.map((x) => {
      const line = el("p");
      line.append(el("strong", x.kind + ": "), x.text);
      return line;
    }));
    $("looked").replaceChildren();
    if (p.looked.length) {
      $("looked").append(el("dt", "Where it looked", "head"), ...p.looked.map(([what, found]) => {
        const row = el("div");
        row.append(el("dt", what), el("dd", found));
        return row;
      }));
    }

    $("file").hidden = fixed || !c;
    $("file").textContent = c ? (chosen || (ask && !decided(p)) ? "File as " : "Keep as ") + c.name : "";
    $("file").classList.toggle("wide", !!c && c.name.length > 10);
    $("choose").hidden = fixed || p.transfer;                   // a transfer has no category to change
    $("choose").textContent = picking ? "Close list" : c ? "Choose another" : "Pick a category";
    $("choose").setAttribute("aria-expanded", picking);
    $("choose").classList.toggle("solid", !c && !picking);
    $("skip").textContent = ask && !decided(p) ? "Skip" : "Next";
    const waiting = pay.filter((x) => x.waiting && x.run === p.run && !decided(x)).length;
    $("agent").hidden = !(p.waiting && !decided(p));
    $("agent").textContent = "Let the agent look into " + (waiting > 1 ? "these " + waiting : "this");
    $("picker").hidden = !picking;
    $("one").classList.toggle("picking", picking);
    if (picking) drawChoices();

    $("more").hidden = fixed;
    document.querySelectorAll(".flag").forEach((b) => b.setAttribute("aria-pressed", p.flags.includes(b.dataset.flag)));
    $("note").value = p.note;
    $("leave").hidden = p.decision === "rejected";
    $("source").href = "/file/" + encodeURIComponent(p.run);
  }
  function drawChoices() {
    const want = $("find").value.trim().toLowerCase();
    // Names already used in this month come first: they are the likely ones.
    const used = new Set(pay.map((p) => p.category && p.category.uid));
    const fits = D.categories.filter((c) => (c.name + " " + c.parent).toLowerCase().includes(want))
      .sort((a, b) => used.has(b.uid) - used.has(a.uid));
    const twice = new Set(D.categories.map((c) => c.name).filter((n, i, all) => all.indexOf(n) !== i));
    $("choices").replaceChildren(...fits.map((c) => {
      const b = el("button", twice.has(c.name) && c.parent ? c.parent + ", " + c.name : c.name, "chip");
      b.type = "button";
      [b.style.background, b.style.color] = c.colours;
      b.addEventListener("click", () => { chosen = { uid: c.uid, name: c.name }; picking = false; draw(); $("file").focus(); });
      return b;
    }));
    if (!fits.length) $("choices").append(el("span", "No category has that name.", "quiet"));
  }
  function drawAll() {
    const left = open().length, live = pay.filter((p) => p.state !== "logged");
    const sorted = live.filter((p) => !decided(p) && p.state === "sorted").length;
    const mine = live.filter(decided).length, out = live.filter((p) => p.decision === "rejected").length;
    field(left ? D.blank : D.done);
    $("headline").textContent = signed ? month + " is signed off." : left ? plural(left, "payment needs you", "payments need you") : month + " is sorted.";
    $("go").hidden = !!signed || !pay.length;
    if (signed) {
      $("summary").textContent = [plural(signed.saved, "payment is", "payments are") + " in the copy of your expense app, and in a CSV file you can import.",
        signed.known ? plural(signed.known, "was", "were") + " already there." : "",
        signed.stuck ? plural(signed.stuck, "was", "were") + " not saved, because the other account or the category is not known." : ""].filter(Boolean).join(" ");
    } else if (left) {
      $("summary").textContent = plural(pay.length - left, "other is", "others are") + " sorted. Open any payment below to see why it was filed that way.";
      $("go").textContent = "Show me the next one";
    } else {
      $("summary").textContent = (mine && !before ? "You checked " + mine + ". " : "")
        + (sorted ? (mine ? "The other " : "All ") + sorted + (sorted === 1 ? " was" : " were") + " sorted for you, so look through the list first. " : "")
        + (before ? "It was signed off before, so this only adds what is new. " : "Signing off writes to a copy of your expense app and a CSV file, never to the original.");
      $("go").textContent = "Sign off " + plural(live.length - out, "payment", "payments");
    }
    $("rows").replaceChildren(...pay.map((p, i) => {
      const tr = el("tr"), name = el("td"), cat = el("td"), b = el("button", p.line.join(""));
      b.type = "button";
      b.addEventListener("click", () => show(i));
      name.append(b);
      const c = p.category, tag = el("span", c ? c.name : "No idea", "tag");
      [tag.style.background, tag.style.color] = colourOf(c);
      cat.append(tag);
      tr.append(el("td", p.day), name, cat, el("td", p.state === "ask" && !decided(p) ? "Needs you" : p.sure), el("td", (p.incoming ? "+" : "") + p.amount, "num"));
      return tr;
    }));
  }
  function drawFoot() {
    const left = open().length;
    $("foot").hidden = !pay.length;
    $("strip").style.setProperty("--gap", pay.length > 45 ? "2px" : "");
    $("strip").replaceChildren(...pay.map((p, i) => {
      const b = el("button");
      b.type = "button";
      b.className = p.state === "ask" && !decided(p) ? "ask" : p.decision === "rejected" ? "out" : "";
      b.title = p.day + ", " + p.line.join("") + ", " + p.amount;
      b.setAttribute("aria-label", b.title + (b.className === "ask" ? ", needs you" : ""));
      if (view === "one" && i === at) b.setAttribute("aria-current", "true");
      b.addEventListener("click", () => show(i));
      return b;
    }));
    const tally = left ? pay.length - left + " sorted, " + left + (left === 1 ? " needs you" : " need you") : "All " + pay.length + " sorted";
    $("tally").textContent = (message ? message + " " : "") + tally;
    $("undo").hidden = !last;
    if (pay.length) { $("from").textContent = pay[0].day; $("to").textContent = pay[pay.length - 1].day; }
  }
  function draw(moved) {
    $("one").hidden = view !== "one";
    $("all").hidden = view !== "all";
    view === "one" ? drawOne() : drawAll();
    drawFoot();
    $("see").textContent = view === "one" ? "All payments" : "One at a time";
    if (!moved) return;
    // Focus follows the content, so a second Enter cannot file the next payment unseen.
    $("more").open = false;
    $("find").value = "";
    (view === "one" ? $("category") : $("headline")).focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }

  // ---- signing off ----
  async function signOff() {
    if (busy) return;
    busy = true;
    $("go").disabled = true;
    const total = { saved: 0, known: 0, stuck: 0 };
    try {
      for (const run of D.runs) {
        const mine = pay.filter((p) => p.run === run.id && p.state === "sorted" && !decided(p));
        const j = await post("/commit", run.id, Object.fromEntries(mine.map((p) => [p.id, entry(p, "approved")])));
        mine.forEach((p) => Object.assign(p, { decision: "approved", sure: approved(p) }));
        total.saved += (j.db_inserted || 0) - (j.transfers || 0);           // a transfer is written as two rows
        total.known += j.skipped_duplicate || 0;
        total.stuck += j.skipped_incomplete || 0;
      }
      signed = total; last = null; message = "";
    } catch (e) { message = "Sign-off stopped: " + e.message; }
    busy = false;
    $("go").disabled = false;
    draw(true);
  }

  // ---- wiring ----
  $("file").addEventListener("click", () => decide(pay[at], "approved", catOf(pay[at])));
  $("choose").addEventListener("click", () => { picking = !picking; draw(); if (picking) $("find").focus(); });
  $("find").addEventListener("input", drawChoices);
  $("skip").addEventListener("click", () => {
    const p = pay[at];
    message = "";
    if (p.state === "ask" && !decided(p)) { skipped.add(p.id); toNext(); } else step(1);
  });
  $("leave").addEventListener("click", () => decide(pay[at], "rejected"));
  $("undo").addEventListener("click", undo);
  $("see").addEventListener("click", () => (view === "one" ? showAll() : open().length ? toNext() : show(at)));
  $("go").addEventListener("click", () => (open().length ? toNext() : signOff()));
  $("agent").addEventListener("click", async () => {
    $("agent").disabled = true;
    $("agent").textContent = "The agent is looking. This can take a minute.";
    try { await post("/agent", pay[at].run, {}); location.reload(); }
    catch (e) { message = "The agent could not start: " + e.message; $("agent").disabled = false; draw(); }
  });
  const jot = async () => {
    try { await save(pay[at]); message = "Saved."; } catch (e) { message = "That was not saved: " + e.message; }
    drawFoot();
  };
  document.querySelectorAll(".flag").forEach((b) => b.addEventListener("click", () => {
    const p = pay[at], f = b.dataset.flag;
    p.flags = p.flags.includes(f) ? p.flags.filter((x) => x !== f) : [...p.flags, f];
    b.setAttribute("aria-pressed", p.flags.includes(f));
    jot();
  }));
  $("note").addEventListener("change", () => { pay[at].note = $("note").value.trim(); jot(); });
  document.addEventListener("keydown", (e) => {
    if (view !== "one" || e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
    if (e.key === "ArrowLeft") step(-1);
    if (e.key === "ArrowRight") step(1);
  });

  open().length ? toNext() : showAll();
})();
