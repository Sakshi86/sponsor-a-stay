{
  const F = window.SASFeatures, M = window.SASModel;
  const KEY = "sas.v1";
  const CLASS_LABELS = ["Same day", "Within a week", "Within a month", "1 to 3 months", "Over 100 days"];
  const RATE_LIMIT = 3; // sponsorships per device per hour
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const rm = (n) => "RM " + Math.round(n).toLocaleString("en-MY");

  let model = null;
  let state = load();
  let checkoutPet = null, checkoutMonths = 1, lastShare = "";

  function load() {
    const base = { userPets: [], sponsorships: [], costs: JSON.parse(JSON.stringify(window.SAS_DEFAULT_COSTS)), verified: {} };
    try { const s = JSON.parse(localStorage.getItem(KEY)); return s ? { ...base, ...s } : base; } catch { return base; }
  }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private mode: keep in memory */ } }

  function allPets() { return [...window.SAS_DEMO_PETS, ...state.userPets].map(score); }
  function monthlyCost(p) {
    const size = p.MaturitySize in state.costs[p.Type] ? p.MaturitySize : "Medium";
    return state.costs[p.Type][size];
  }
  function score(p) {
    const probs = M.predictProba(model, F.toVector(F.featurize(p), model.features));
    const months = M.expectedMonths(model, probs);
    const funded = state.sponsorships.filter((s) => s.petId === p.id);
    return { ...p, probs, months, cls: M.waitClass(model, probs), cost: monthlyCost(p),
      monthsFunded: funded.reduce((a, s) => a + s.months, 0), raised: funded.reduce((a, s) => a + s.amount, 0),
      isVerified: p.verified || !!state.verified[p.id] };
  }
  const waitText = (m) => m < 0.5 ? "a few weeks" : m < 1.25 ? "about a month" : `about ${m.toFixed(1)} months`;

  function petFace(p, size = 120) {
    const fill = { Black: "#2b2b2b", Brown: "#8a5a3b", Golden: "#e0a63a", Cream: "#f1dfbf", Gray: "#8c8f96", White: "#f7f7f5", Yellow: "#f2cf5b" }[p.Color1] || "#b9a58f";
    const ink = ["Black", "Brown", "Gray"].includes(p.Color1) ? "#fff" : "#2b2b2b";
    const ears = p.Type === "Cat"
      ? `<path d="M22 46 L30 10 L52 34Z M98 46 L90 10 L68 34Z" fill="${fill}" stroke="#2b2b2b" stroke-width="3" stroke-linejoin="round"/>`
      : `<path d="M20 40 C8 52 10 84 26 88 L36 46Z M100 40 C112 52 110 84 94 88 L84 46Z" fill="${fill}" stroke="#2b2b2b" stroke-width="3" stroke-linejoin="round"/>`;
    const whisk = p.Type === "Cat" ? `<path d="M40 78 H18 M40 84 L20 90 M80 78 H102 M80 84 L100 90" stroke="${ink}" stroke-width="2" stroke-linecap="round"/>` : "";
    return `<svg viewBox="0 0 120 120" width="${size}" height="${size}" role="img" aria-label="${esc(p.Type)} drawing">
      ${ears}<circle cx="60" cy="66" r="40" fill="${fill}" stroke="#2b2b2b" stroke-width="3"/>
      <circle cx="46" cy="60" r="5" fill="${ink}"/><circle cx="74" cy="60" r="5" fill="${ink}"/>
      <path d="M54 74 h12 l-6 7z" fill="${ink}"/>${whisk}
      <path d="M52 86 q8 6 16 0" fill="none" stroke="${ink}" stroke-width="2.5" stroke-linecap="round"/></svg>`;
  }
  function badge(p) { return p.isVerified ? `<span class="tag ok">Verified shelter</span>` : `<span class="tag warn">Awaiting shelter check</span>`; }
  function bars(p) {
    return CLASS_LABELS.map((l, i) => `<div class="bar"><span>${l}</span><b style="width:${Math.max(2, p.probs[i] * 100).toFixed(1)}%"></b><em>${Math.round(p.probs[i] * 100)}%</em></div>`).join("");
  }

  // ---------- views ----------
  function viewPets() {
    const pets = allPets().sort((a, b) => b.months - a.months);
    const total = state.sponsorships.reduce((a, s) => a + s.amount, 0);
    return `<section class="hero"><div class="wrap">
        <h1>Sponsor a stay for the pets who will wait longest</h1>
        <p>A model trained on 11,500 PetFinder.my listings predicts each pet's wait for a home. You cover their food and vet care, one month at a time, until they're adopted.</p>
        <div class="figs"><div><strong>${pets.length}</strong>pets listed</div><div><strong>${state.sponsorships.length}</strong>stays sponsored</div><div><strong>${rm(total)}</strong>raised in test mode</div></div>
      </div></section>
      <section class="wrap"><p class="note">Demo pets are made up. Payments are simulated and no money moves.</p>
      <div class="grid">${pets.map((p) => `<a class="card" href="#pet-${esc(p.id)}">
          <div class="face">${petFace(p, 96)}</div>
          <div><h3>${esc(p.name)}</h3><p class="meta">${esc(p.Type)} · ${ageText(p.Age)} · ${esc(p.shelter || "Your shelter")}</p>
          <p class="wait">Likely wait: <b>${waitText(p.months)}</b></p>
          <p class="ask">${rm(p.cost)} covers a month</p>
          <p class="meta">${p.monthsFunded ? `${p.monthsFunded} month${p.monthsFunded > 1 ? "s" : ""} funded` : "No months funded yet"}</p>${badge(p)}</div></a>`).join("")}</div></section>`;
  }

  function ageText(a) { a = Number(a) || 0; return a < 12 ? `${a} month${a === 1 ? "" : "s"} old` : `${Math.floor(a / 12)} year${a >= 24 ? "s" : ""} old`; }

  function viewPet(id) {
    const p = allPets().find((x) => x.id === id);
    if (!p) return `<section class="wrap"><h2>That pet isn't listed any more</h2><p><a href="#pets">Back to all pets</a></p></section>`;
    const stay = Math.max(1, Math.round(p.months));
    const opts = [[1, "One month"], [3, "Three months"], [stay, `Their likely stay (${stay} month${stay > 1 ? "s" : ""})`]]
      .filter((o, i, a) => a.findIndex((x) => x[0] === o[0]) === i);
    return `<section class="wrap pet">
      <a class="back" href="#pets">All pets</a>
      <div class="petgrid"><div class="face big">${petFace(p, 220)}</div>
      <div><h2>${esc(p.name)}</h2><p class="meta">${esc(p.Type)} · ${esc(p.Gender)} · ${ageText(p.Age)} · ${esc(p.Breed1 || "Mixed")} · ${esc(p.shelter || "Your shelter")}</p>${badge(p)}
        <p class="story">${esc(p.Description || "No story yet.")}</p>
        <div class="askbox"><p class="big">${esc(p.name)} will likely wait <b>${waitText(p.months)}</b> for a home.</p>
          <p><b>${rm(p.cost)}</b> covers a month of ${esc(p.name)}'s food and vet care.</p>
          <div class="opts">${opts.map(([m, l]) => `<button class="opt" data-m="${m}">${l}<small>${rm(m * p.cost)}</small></button>`).join("")}</div>
          <p class="meta">${p.monthsFunded} month${p.monthsFunded === 1 ? "" : "s"} funded so far · ${rm(p.raised)} raised</p></div>
      </div></div>
      <h3>How long pets like ${esc(p.name)} usually wait</h3>
      <div class="bars">${bars(p)}</div>
      <p class="note">The model's chance for each waiting time, learned from past PetFinder.my listings. It's an estimate to size the ask, not a promise.</p></section>`;
  }

  function viewAdd() {
    const sel = (id, label, opts, v) => `<label>${label}<select id="${id}">${opts.map((o) => `<option${o === v ? " selected" : ""}>${o}</option>`).join("")}</select></label>`;
    return `<section class="wrap add"><h2>Add a pet</h2>
      <p>Fill in what you know, or describe the pet in a voice note. The prediction updates as you type.</p>
      <div class="addgrid"><form id="addform">
        <label>Name<input id="f-name" required maxlength="40" placeholder="Bruno"></label>
        <div class="row">${sel("f-type", "Species", ["Dog", "Cat"], "Dog")}${sel("f-gender", "Sex", ["Male", "Female"], "Male")}
          <label>Age in months<input id="f-age" type="number" min="0" max="240" value="12"></label></div>
        <div class="row"><label>Breed<input id="f-breed" placeholder="Mixed Breed" list="breeds"></label>
          ${sel("f-size", "Adult size", ["Small", "Medium", "Large", "Extra Large"], "Medium")}${sel("f-fur", "Fur", ["Short", "Medium", "Long"], "Short")}</div>
        <datalist id="breeds"><option>Mixed Breed<option>Domestic Short Hair<option>Domestic Medium Hair<option>Domestic Long Hair<option>Poodle<option>Shih Tzu<option>Persian<option>Siamese<option>Labrador Retriever</datalist>
        <div class="row">${sel("f-c1", "Main colour", ["Black", "Brown", "Golden", "Cream", "Gray", "White", "Yellow"], "Black")}
          ${sel("f-c2", "Second colour", ["No Color", "Black", "Brown", "Golden", "Cream", "Gray", "White", "Yellow"], "No Color")}
          ${sel("f-health", "Health", ["Healthy", "Minor Injury", "Serious Injury"], "Healthy")}</div>
        <div class="row">${sel("f-vacc", "Vaccinated", ["Yes", "No", "Not Sure"], "Not Sure")}${sel("f-ster", "Sterilised", ["Yes", "No", "Not Sure"], "Not Sure")}
          <label>Adoption fee (RM)<input id="f-fee" type="number" min="0" max="3000" value="0"></label></div>
        <div class="row"><label>Photos<input id="f-photos" type="number" min="0" max="30" value="1"></label>
          <label>Shelter<input id="f-shelter" maxlength="60" placeholder="Your shelter"></label></div>
        <label>Story<textarea id="f-desc" rows="5" maxlength="2000" placeholder="Where they were found, personality, health, training"></textarea></label>
        <div class="voice"><button type="button" id="mic" hidden>Record a voice note</button>
          <select id="f-lang" aria-label="Voice language" hidden><option value="en-MY">English</option><option value="ms-MY">Bahasa Melayu</option><option value="hi-IN">Hindi</option></select>
          <span id="micstate" class="meta"></span></div>
        <button class="primary" type="submit">Publish appeal</button>
      </form>
      <aside id="preview" class="askbox"></aside></div></section>`;
  }

  function formPet() {
    const v = (id) => $("#" + id).value;
    return { id: "u" + Date.now().toString(36), name: v("f-name").trim() || "New pet", Type: v("f-type"), Gender: v("f-gender"), Age: Number(v("f-age")) || 0,
      Breed1: v("f-breed").trim() || "Mixed Breed", MaturitySize: v("f-size"), FurLength: v("f-fur"), Color1: v("f-c1"), Color2: v("f-c2"),
      Health: v("f-health"), Vaccinated: v("f-vacc"), Sterilized: v("f-ster"), Fee: Number(v("f-fee")) || 0, PhotoAmt: Number(v("f-photos")) || 0,
      shelter: v("f-shelter").trim() || "Your shelter", Description: v("f-desc"), verified: false };
  }
  function updatePreview() {
    const el = $("#preview"); if (!el) return;
    const p = score(formPet());
    el.innerHTML = `<div class="face">${petFace(p, 110)}</div><p class="big">${esc(p.name)} will likely wait <b>${waitText(p.months)}</b>.</p>
      <p>Suggested ask: <b>${rm(p.cost)}</b> a month. Change the monthly cost on the dashboard.</p><div class="bars">${bars(p)}</div>
      <p class="note">Tip: more photos and a fuller story usually shorten the wait.</p>`;
  }
  // Pull obvious facts out of a voice note (English, Malay and Hindi words).
  function parseVoice(text) {
    const t = text.toLowerCase();
    if (/\b(cat|kitten|kucing|billi)\b/.test(t)) $("#f-type").value = "Cat";
    else if (/\b(dog|puppy|anjing|kutta)\b/.test(t)) $("#f-type").value = "Dog";
    if (/\b(female|girl|betina)\b/.test(t)) $("#f-gender").value = "Female";
    else if (/\b(male|boy|jantan)\b/.test(t)) $("#f-gender").value = "Male";
    const m = t.match(/(\d+)\s*(month|months|bulan|mahine)/); const y = t.match(/(\d+)\s*(year|years|tahun|saal)/);
    if (m) $("#f-age").value = m[1]; else if (y) $("#f-age").value = Number(y[1]) * 12;
    if (/vaccinated|sudah vaksin/.test(t)) $("#f-vacc").value = "Yes";
    if (/neutered|spayed|sterilised|sterilized|dimandulkan/.test(t)) $("#f-ster").value = "Yes";
  }
  async function setupVoice() {
    const mic = $("#mic"), stateEl = $("#micstate"), desc = $("#f-desc"), lang = $("#f-lang");
    const addText = (txt) => { desc.value = (desc.value ? desc.value.trimEnd() + " " : "") + txt; parseVoice(desc.value); updatePreview(); };
    let dict = null;
    try { dict = window.claude?.use ? await window.claude.use("dictation") : null; } catch { dict = null; }
    if (!$("#mic")) return; // view changed while waiting
    if (dict) {
      mic.hidden = false; let on = false;
      dict.onFinal(({ text }) => addText(text));
      dict.onState(({ state: s }) => { on = s === "listening"; mic.textContent = on ? "Stop recording" : "Record a voice note"; stateEl.textContent = on ? "Listening" : ""; });
      mic.onclick = () => { if (on) dict.stop(); else dict.start().catch(() => { stateEl.textContent = "Voice isn't available here, so type the story instead."; }); };
      return;
    }
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return;
    mic.hidden = false; lang.hidden = false; let rec = null;
    mic.onclick = () => {
      if (rec) { rec.stop(); return; }
      rec = new SR(); rec.lang = lang.value; rec.interimResults = false; rec.continuous = true;
      rec.onresult = (e) => { for (let i = e.resultIndex; i < e.results.length; i++) if (e.results[i].isFinal) addText(e.results[i][0].transcript); };
      rec.onend = () => { rec = null; mic.textContent = "Record a voice note"; stateEl.textContent = ""; };
      rec.onerror = () => { stateEl.textContent = "Voice isn't available here, so type the story instead."; };
      try { rec.start(); mic.textContent = "Stop recording"; stateEl.textContent = "Listening"; } catch { rec = null; }
    };
  }

  function viewDashboard() {
    const pets = allPets().sort((a, b) => b.months - a.months);
    const total = state.sponsorships.reduce((a, s) => a + s.amount, 0);
    const months = state.sponsorships.reduce((a, s) => a + s.months, 0);
    const sizes = ["Small", "Medium", "Large", "Extra Large"];
    return `<section class="wrap dash"><h2>Shelter dashboard</h2>
      <div class="figs dark"><div><strong>${rm(total)}</strong>raised (test mode)</div><div><strong>${months}</strong>months of care funded</div>
        <div><strong>${new Set(state.sponsorships.map((s) => s.donor)).size}</strong>sponsors</div><div><strong>${pets.filter((p) => !p.monthsFunded).length}</strong>pets with no months funded</div></div>
      <h3>Pets, longest likely wait first</h3>
      <div class="scroll"><table class="stack"><thead><tr><th>Pet</th><th>Likely wait</th><th>Month ask</th><th>Funded</th><th>Raised</th><th>Status</th></tr></thead>
      <tbody>${pets.map((p) => `<tr><td><a href="#pet-${esc(p.id)}">${esc(p.name)}</a></td><td>${p.months.toFixed(1)} mo</td><td>${rm(p.cost)}</td><td>${p.monthsFunded} mo</td><td>${rm(p.raised)}</td>
        <td>${p.isVerified ? "Verified" : `<button class="small" data-verify="${esc(p.id)}">Mark verified</button>`}</td></tr>`).join("")}</tbody></table></div>
      <h3>Monthly care cost (RM)</h3><p class="meta">Food and vet care for one pet for a month. These set every ask, so use your shelter's real numbers.</p>
      <div class="scroll"><table><thead><tr><th></th>${sizes.map((s) => `<th>${s}</th>`).join("")}</tr></thead>
      <tbody>${["Cat", "Dog"].map((t) => `<tr><th>${t}</th>${sizes.map((s) => `<td><input class="cost" type="number" min="10" max="2000" id="cost-${t}-${s.replace(" ", "")}" data-t="${t}" data-s="${s}" value="${state.costs[t][s]}"></td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <h3>Recent sponsorships</h3>
      ${state.sponsorships.length ? `<ul class="log">${state.sponsorships.slice(-12).reverse().map((s) => `<li>${new Date(s.at).toLocaleString()} · ${esc(s.donor)} sponsored ${s.months} month${s.months > 1 ? "s" : ""} for ${esc(s.petName)} · ${rm(s.amount)}</li>`).join("")}</ul>` : `<p class="meta">None yet. Open a pet and sponsor a month to see it here.</p>`}
      <p class="safe">Safeguards: each device can sponsor at most ${RATE_LIMIT} times an hour, new pets show as awaiting a shelter check until you verify them, and the notebook flags unusual payment bursts in the log before money is counted.</p>
      <div class="confirm"><button class="small" id="reset">Reset demo data</button><span id="reset-q" hidden>Clear all test sponsorships and added pets? <button class="small danger" id="reset-yes">Clear</button> <button class="small" id="reset-no">Keep</button></span></div>
      </section>`;
  }

  function viewModel() {
    const v = model.validation || {};
    const rows = Object.values(v);
    return `<section class="wrap"><h2>How the model works</h2>
      <p>A LightGBM classifier predicts AdoptionSpeed, one of five waiting times, from details a rescuer can give for a new pet: species, age, breed, sex, colours, size, fur, vaccination, sterilisation, health, fee, photo count, story length and a few story keywords. It was trained on ${model.n_rows.toLocaleString()} listings (${esc(model.trained_on)}) and runs entirely in this browser, from a ${model.trees.length}-tree file.</p>
      <div class="scroll"><table><thead><tr><th>Model</th><th>Kappa (best class)</th><th>Kappa (tuned cut-offs)</th><th>Log loss</th></tr></thead>
      <tbody>${rows.map((r) => `<tr><td>${esc(r.model)}</td><td>${r.qwk_argmax.toFixed(3)}</td><td>${r.qwk_tuned.toFixed(3)}</td><td>${r.logloss.toFixed(3)}</td></tr>`).join("")}</tbody></table></div>
      <p class="note">Quadratic weighted kappa on 5-fold out-of-fold predictions; higher is better, 0 is chance. The full Kaggle notebook validates by rescuer, so one rescuer's pets never appear in both training and test.</p>
      <h3>From prediction to ask</h3><p>Each waiting time gets a midpoint (same day 0, within a week 0.13, within a month 0.63, one to three months 2, over 100 days capped at 4 months). Expected months is the probability-weighted sum. The ask is the shelter's monthly care cost for that species and size, and pets with the longest expected stay are listed first.</p></section>`;
  }

  // ---------- checkout ----------
  function openCheckout(p, months) {
    checkoutPet = p; checkoutMonths = months;
    $("#co-title").textContent = `Sponsor ${months} month${months > 1 ? "s" : ""} for ${p.name}`;
    $("#co-amount").textContent = rm(months * p.cost);
    $("#co-msg").textContent = ""; $("#co-body").hidden = false; $("#co-done").hidden = true;
    $("#checkout").hidden = false; $("#co-name").focus();
  }
  function recentCount() { const hour = Date.now() - 3600e3; return state.sponsorships.filter((s) => s.device && s.at > hour).length; }
  function confirmCheckout() {
    if (recentCount() >= RATE_LIMIT) { $("#co-msg").textContent = `This device has reached ${RATE_LIMIT} sponsorships in the last hour. Please try again later.`; return; }
    const p = checkoutPet, donor = $("#co-name").value.trim() || "Anonymous";
    state.sponsorships.push({ id: "s" + Date.now().toString(36), petId: p.id, petName: p.name, months: checkoutMonths, amount: checkoutMonths * p.cost, donor, at: Date.now(), device: true });
    save();
    lastShare = `I just covered ${checkoutMonths} month${checkoutMonths > 1 ? "s" : ""} of food and vet care for ${p.name}, a ${p.Type.toLowerCase()} waiting for a home. You can sponsor a stay too.`;
    $("#co-share").textContent = lastShare;
    $("#co-body").hidden = true; $("#co-done").hidden = false; $("#co-copied").textContent = "";
  }

  // ---------- router ----------
  function render() {
    const h = location.hash.slice(1) || "pets";
    let html;
    if (h.startsWith("pet-")) html = viewPet(h.slice(4));
    else html = ({ pets: viewPets, add: viewAdd, dashboard: viewDashboard, model: viewModel }[h] || viewPets)();
    $("#main").innerHTML = html;
    document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + (h.startsWith("pet-") ? "pets" : h)));
    if (h === "add") { updatePreview(); setupVoice(); }
    window.scrollTo(0, 0);
  }

  document.addEventListener("click", (e) => {
    const opt = e.target.closest(".opt");
    if (opt) { const id = location.hash.slice(5); const p = allPets().find((x) => x.id === id); if (p) openCheckout(p, Number(opt.dataset.m)); return; }
    const ver = e.target.closest("[data-verify]");
    if (ver) { state.verified[ver.dataset.verify] = true; save(); render(); return; }
    if (e.target.id === "reset") { $("#reset-q").hidden = false; return; }
    if (e.target.id === "reset-no") { $("#reset-q").hidden = true; return; }
    if (e.target.id === "reset-yes") { state = { userPets: [], sponsorships: [], costs: JSON.parse(JSON.stringify(window.SAS_DEFAULT_COSTS)), verified: {} }; save(); render(); return; }
    if (e.target.id === "co-confirm") { confirmCheckout(); return; }
    if (e.target.id === "co-cancel" || e.target.id === "co-close") { $("#checkout").hidden = true; render(); return; }
    if (e.target.id === "co-copy") { navigator.clipboard?.writeText(lastShare).then(() => { $("#co-copied").textContent = "Copied"; }, () => { $("#co-copied").textContent = "Copy isn't allowed here, so select the text instead."; }); }
  });
  document.addEventListener("input", (e) => {
    if (e.target.closest("#addform")) updatePreview();
    if (e.target.classList.contains("cost")) { const v = Number(e.target.value); if (v >= 10 && v <= 2000) { state.costs[e.target.dataset.t][e.target.dataset.s] = v; save(); } }
  });
  document.addEventListener("change", (e) => { if (e.target.closest("#addform")) updatePreview(); });
  document.addEventListener("submit", (e) => {
    if (e.target.id !== "addform") return;
    e.preventDefault();
    const p = formPet(); state.userPets.push(p); save(); e.target.reset(); location.hash = "pet-" + p.id;
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#checkout").hidden) { $("#checkout").hidden = true; render(); } });
  addEventListener("hashchange", render);

  fetch("model.json").then((r) => r.json()).then((m) => { model = m; render(); })
    .catch(() => { $("#main").innerHTML = `<section class="wrap"><h2>The model didn't load</h2><p>Refresh the page to try again.</p></section>`; });
}
