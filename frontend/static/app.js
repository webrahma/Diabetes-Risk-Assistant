const $ = (id) => document.getElementById(id);

const API_BASE =
    window.location.origin &&
        window.location.origin.startsWith("http") &&
        window.location.port === "8000"
        ? ""
        : "http://127.0.0.1:8000";

function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
        return window.crypto.randomUUID();
    }
    return `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

let sessionId = createSessionId();
let history = [];
let lastAnswer = "";

/* ================= i18n ================= */
const I18N = {
    en: {
        brandName: "DiabetesCare",
        subtitle: "Diabetes Risk Assessment & Care Expert",
        noticeTitle: "Clinical Notice:",
        noticeBody: "AI-assisted diabetes risk assessment and guidance only — not a clinical diagnosis or medication prescription. Seek urgent medical care immediately for severe symptoms (very low/high blood sugar, confusion, chest pain, or rapid breathing).",
        assistantName: "Diabetes Risk Expert",
        assistantMeta: "Multi-Tool AI · ML Model, Neo4j Graph & RAG",
        you: "You",
        welcome: "Hello! Ask about diabetes symptoms, screening tests, or prevention. Share your biological sex, age, BMI, blood glucose, and HbA1c to get an AI-powered diabetes risk assessment.",
        s1: "I am a 48-year-old male, blood glucose 145 mg/dL, HbA1c 6.8%, and BMI 31. What is my risk?",
        s2: "What are the early symptoms of Type 2 diabetes?",
        s3: "What is the difference between HbA1c and fasting blood sugar?",
        s4: "How can I prevent Type 2 diabetes through diet and exercise?",
        newChat: "New Chat",
        listen: "Listen",
        placeholder: "Ask about diabetes risk, symptoms, or share glucose, HbA1c, BMI, age & sex...",
        send: "Send",
        footnote: "For severe hypoglycemia or diabetic emergencies, contact emergency services immediately.",
        thinking: "Analyzing diabetes data & running tools...",
        traceTitle: "Agent Trace",
        iterations: "Iterations",
        toolsUsed: "Tool Calls",
        noTools: "No external tools were required for this response.",
        copy: "Copy",
        copied: "Copied",
        speak: "Listen",
        errorPrefix: "Error",
        requestFailed: "Request failed",
        askFirst: "Ask a question first.",
        noTTS: "Speech synthesis is not supported in this browser.",
        switchLang: "التبديل إلى العربية",
        riskTitle: "Quick Risk Assessment",
        fSex: "Biological sex", fChoose: "Choose…", fFemale: "Female", fMale: "Male",
        fAge: "Age (years)", fBmi: "BMI", fGlucose: "Blood glucose (mg/dL)", fHba1c: "HbA1c (%)",
        fUnknown: "I don't know my HbA1c", bmiHelp: "Don't know your BMI? Calculate it",
        fWeight: "Weight (kg)", fHeight: "Height (cm)", riskSubmit: "Assess my risk",
    },
    ar: {
        brandName: "ديابيتس كير",
        subtitle: "خبير تقييم مخاطر السكري والرعاية الصحية",
        noticeTitle: "تنبيه طبي:",
        noticeBody: "تقييم ذكي لمخاطر السكري وإرشادات عامة فقط — ولا يغني عن التشخيص الطبي أو وصف الأدوية. اطلب الرعاية الطارئة فوراً عند الأعراض الحادة (هبوط أو ارتفاع حاد في السكر، تشوش الوعي، ألم الصدر، أو ضيق التنفس).",
        assistantName: "خبير مخاطر السكري",
        assistantMeta: "وكيل ذكي متعدد الأدوات · ML و Neo4j و RAG",
        you: "أنت",
        welcome: "أهلاً بك! اسأل عن أعراض السكري، التحاليل، أو طرق الوقاية. شاركني الجنس والعمر ومؤشر كتلة الجسم (BMI) ومستوى السكر بالدم والسكر التراكمي (HbA1c) لتقييم مستوى الخطورة.",
        s1: "أنا رجل عمري ٤٨ سنة، سكر الدم ١٤٥، السكر التراكمي ٦.٨٪، ومؤشر كتلة الجسم ٣١. ما هي نسبة خطورتي؟",
        s2: "ما هي الأعراض المبكرة لمرض السكري من النوع الثاني؟",
        s3: "ما الفرق بين تحليل السكر التراكمي (HbA1c) والسكر الصائم؟",
        s4: "كيف أقي نفسي من السكري عبر التغذية والرياضة؟",
        newChat: "محادثة جديدة",
        listen: "استماع",
        placeholder: "اسأل عن السكري أو الأعراض، أو أدخل السكر وHbA1c وBMI والعمر والجنس...",
        send: "إرسال",
        footnote: "في حالات الهبوط الحاد للسكر أو الطوارئ، اتصل بالإسعاف فوراً.",
        thinking: "جارٍ تحليل بيانات السكري وتشغيل الأدوات...",
        traceTitle: "تتبع عمل الوكيل",
        iterations: "اللفات",
        toolsUsed: "الأدوات",
        noTools: "لم يحتج الوكيل لاستدعاء أدوات خارجية لهذا الرد.",
        copy: "نسخ",
        copied: "تم النسخ",
        speak: "استماع",
        errorPrefix: "خطأ",
        requestFailed: "فشل الطلب",
        askFirst: "اسأل سؤالاً أولاً.",
        noTTS: "المتصفح لا يدعم القراءة الصوتية.",
        switchLang: "Switch to English",
        riskTitle: "تقييم سريع للخطورة",
        fSex: "الجنس", fChoose: "اختر…", fFemale: "أنثى", fMale: "ذكر",
        fAge: "العمر (بالسنوات)", fBmi: "مؤشر كتلة الجسم (BMI)", fGlucose: "مستوى السكر في الدم (mg/dL)",
        fHba1c: "السكر التراكمي (HbA1c %)", fUnknown: "لا أعرف السكر التراكمي",
        bmiHelp: "لا تعرف مؤشر كتلة جسمك؟ احسبه", fWeight: "الوزن (كغ)", fHeight: "الطول (سم)",
        riskSubmit: "قيّم خطورتي",
    },
};

let lang = "en";
try {
    const saved = localStorage.getItem("diabetescare-lang");
    if (saved === "ar" || saved === "en") lang = saved;
} catch { /* storage unavailable */ }

function t(key) {
    return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
}

function applyLanguage() {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
        el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
        el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder));
    });
    const toggle = $("langToggle");
    if (toggle) toggle.setAttribute("aria-label", t("switchLang"));
}

document.addEventListener("click", (e) => {
    if (!e.target.closest("#langToggle")) return;
    lang = lang === "en" ? "ar" : "en";
    try { localStorage.setItem("diabetescare-lang", lang); } catch { /* ignore */ }
    applyLanguage();
});

/* ================= Helpers ================= */
const ICONS = {
    bot: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 12h4.3l1.5-3 3 6 1.5-3h7.3"/></svg>',
    user: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg>',
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    speak: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/></svg>',
};

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatText(text) {
    const lines = escapeHtml(text).split(/\r?\n/);
    let html = "";
    let listType = null;
    const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    const closeList = () => { if (listType) { html += `</${listType}>`; listType = null; } };
    for (const raw of lines) {
        const line = raw.trimEnd();
        const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
        const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
        const heading = line.match(/^\s*#{1,4}\s+(.*)$/);
        if (bullet || numbered) {
            const type = bullet ? "ul" : "ol";
            if (listType !== type) { closeList(); html += `<${type}>`; listType = type; }
            html += `<li>${inline((bullet || numbered)[1])}</li>`;
        } else {
            closeList();
            if (heading) html += `<span class="md-h">${inline(heading[1])}</span>`;
            else html += inline(line) + "\n";
        }
    }
    closeList();
    return html.replace(/\n+$/, "");
}

const hasArabic = (s) => /[\u0600-\u06FF]/.test(s);

function nowTime() {
    return new Date().toLocaleTimeString(lang === "ar" ? "ar-EG" : "en-US", { hour: "2-digit", minute: "2-digit" });
}

function scrollToBottom() {
    const container = $("messages");
    if (container) container.scrollTop = container.scrollHeight;
}

function speak(text, btn) {
    if (!("speechSynthesis" in window)) {
        alert(t("noTTS"));
        return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = hasArabic(text) ? "ar-EG" : "en-US";
    if (btn) {
        btn.classList.add("speaking");
        utterance.onend = utterance.onerror = () => btn.classList.remove("speaking");
    }
    window.speechSynthesis.speak(utterance);
}

/* ================= Messages ================= */
function appendMessage(text, kind = "bot", opts = {}) {
    const container = $("messages");
    if (!container) return null;

    const article = document.createElement("article");
    article.className = `msg ${kind === "user" ? "user-msg" : "bot-msg"}${opts.error ? " msg-error" : ""}`;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.innerHTML = kind === "user" ? ICONS.user : ICONS.bot;

    const card = document.createElement("div");
    card.className = "msg-card";

    const header = document.createElement("div");
    header.className = "msg-header";

    const role = document.createElement("span");
    role.className = "role-tag";
    role.textContent = kind === "user" ? t("you") : t("assistantName");
    header.appendChild(role);

    const time = document.createElement("span");
    time.className = "msg-time";
    time.textContent = nowTime();
    header.appendChild(time);

    const body = document.createElement("div");
    body.className = "msg-body";
    body.setAttribute("dir", "auto");
    body.innerHTML = formatText(text);

    if (kind === "user") card.appendChild(header);
    card.appendChild(body);

    if (kind === "bot" && !opts.error && Array.isArray(opts.logs)) {
        const details = document.createElement("details");
        details.className = "trace-box";
        const iterCount = opts.iterations ?? 0;
        const summary = document.createElement("summary");
        summary.textContent = `${t("traceTitle")} — ${t("iterations")}: ${iterCount} · ${t("toolsUsed")}: ${opts.logs.length}`;
        details.appendChild(summary);

        if (opts.logs.length === 0) {
            const p = document.createElement("p");
            p.className = "trace-empty";
            p.textContent = t("noTools");
            details.appendChild(p);
        } else {
            opts.logs.forEach((entry) => {
                const item = document.createElement("div");
                item.className = "trace-item";
                item.innerHTML = `
                    <div class="trace-head"><strong>#${entry.iteration}</strong> <code>${escapeHtml(entry.selected_action)}</code></div>
                    <pre dir="ltr">${escapeHtml(JSON.stringify({ input: entry.tool_input, output: entry.tool_output }, null, 2))}</pre>
                `;
                details.appendChild(item);
            });
        }
        card.appendChild(details);
    }

    if (kind === "bot" && !opts.error) {
        const actions = document.createElement("div");
        actions.className = "msg-actions";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "icon-btn";
        copyBtn.innerHTML = `${ICONS.copy}<span>${t("copy")}</span>`;
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(text);
                copyBtn.querySelector("span").textContent = t("copied");
                setTimeout(() => { copyBtn.querySelector("span").textContent = t("copy"); }, 1500);
            } catch { /* clipboard unavailable */ }
        };

        const speakBtn = document.createElement("button");
        speakBtn.type = "button";
        speakBtn.className = "icon-btn";
        speakBtn.innerHTML = `${ICONS.speak}<span>${t("speak")}</span>`;
        speakBtn.onclick = () => speak(text, speakBtn);

        actions.appendChild(copyBtn);
        actions.appendChild(speakBtn);
        card.appendChild(actions);
    }

    article.appendChild(avatar);
    article.appendChild(card);
    container.appendChild(article);
    scrollToBottom();
    return article;
}

function showTyping() {
    const container = $("messages");
    if (!container) return null;
    const article = document.createElement("article");
    article.className = "msg bot-msg typing";
    article.innerHTML = `
        <div class="msg-avatar" aria-hidden="true">${ICONS.bot}</div>
        <div class="msg-card">
            <div class="msg-body">
                <svg class="typing-ecg" viewBox="0 0 54 20" aria-hidden="true"><path d="M0 10 H14 L18 3 L23 17 L28 1 L32 19 L36 10 H54"/></svg>
                <span class="shimmer-text">${escapeHtml(t("thinking"))}</span>
            </div>
        </div>`;
    container.appendChild(article);
    scrollToBottom();
    return article;
}

/* ================= Text-to-speech ================= */
const listenBtn = $("listen");
if (listenBtn) {
    listenBtn.onclick = () => {
        if (!lastAnswer) {
            alert(t("askFirst"));
            return;
        }
        speak(lastAnswer, listenBtn);
    };
}

/* ================= New Chat ================= */
const newChatBtn = $("newChat");
if (newChatBtn) {
    newChatBtn.onclick = () => {
        sessionId = createSessionId();
        history = [];
        lastAnswer = "";
        riskForm.reset();
        riskForm.elements.hba1c.disabled = false;
        showRiskForm(false);
        const container = $("messages");
        if (!container) return;
        container.querySelectorAll("article.msg:not(.welcome)").forEach((el) => el.remove());
        const msgInput = $("message");
        if (msgInput) msgInput.focus();
    };
}

/* ================= Suggestions ================= */
document.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    e.preventDefault();
    const msgInput = $("message");
    if (msgInput) msgInput.value = chip.textContent.trim();
    const form = $("chatForm");
    if (form) form.requestSubmit();
});

/* ================= Quick risk form ================= */
const riskForm = $("riskForm");
const riskToggle = $("riskToggle");

function showRiskForm(open) {
    riskForm.hidden = !open;
    riskToggle.setAttribute("aria-expanded", String(open));
}
riskToggle.onclick = () => showRiskForm(riskForm.hidden);

riskForm.addEventListener("input", (e) => {
    const f = riskForm.elements;
    if (e.target === f.noHba1c) {
        f.hba1c.disabled = f.noHba1c.checked;
        if (f.noHba1c.checked) f.hba1c.value = "";
    }
    if ((e.target === f.weight || e.target === f.height) && f.weight.validity.valid && f.height.validity.valid
        && f.weight.value && f.height.value) {
        f.bmi.value = (f.weight.value / (f.height.value / 100) ** 2).toFixed(1);
    }
});

riskForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if ($("sendBtn").disabled) return; // a reply is still pending
    const f = riskForm.elements;
    const unknown = f.noHba1c.checked;
    // The wording is parsed by agent/guardrails.py; tests/test_guardrails.py covers both languages.
    $("message").value = lang === "ar"
        ? `تقييم الخطورة: الجنس: ${f.sex.value === "male" ? "ذكر" : "أنثى"}. العمر: ${f.age.value}. مؤشر كتلة الجسم (BMI): ${f.bmi.value}. سكر الدم: ${f.glucose.value} mg/dL. `
          + (unknown ? "لا أعرف السكر التراكمي (HbA1c)." : `السكر التراكمي (HbA1c): ${f.hba1c.value}%.`)
        : `Risk assessment: Sex: ${f.sex.value}. Age: ${f.age.value}. BMI: ${f.bmi.value}. Blood glucose: ${f.glucose.value} mg/dL. `
          + (unknown ? "I don't know my HbA1c." : `HbA1c: ${f.hba1c.value}%.`);
    showRiskForm(false);
    $("chatForm").requestSubmit();
});

/* ================= Submit chat message ================= */
const chatForm = $("chatForm");
if (chatForm) {
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const msgInput = $("message");
        const sendBtn = $("sendBtn");
        const messageText = msgInput ? msgInput.value.trim() : "";
        if (!messageText) return;

        appendMessage(messageText, "user");
        history.push({ role: "user", content: messageText });
        if (msgInput) msgInput.value = "";
        if (sendBtn) { sendBtn.disabled = true; sendBtn.classList.add("loading"); }
        $("suggestions")?.remove();

        const typing = showTyping();

        try {
            const res = await fetch(`${API_BASE}/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: messageText, session_id: sessionId }),
            });

            let data = {};
            try { data = await res.json(); } catch { /* non-JSON response */ }
            if (!res.ok) {
                throw new Error(data.detail || t("requestFailed"));
            }

            if (data.session_id) sessionId = data.session_id;
            lastAnswer = data.reply || data.answer || "";
            if (typing) typing.remove();
            appendMessage(lastAnswer, "bot", {
                iterations: data.iterations_used ?? 0,
                logs: data.iteration_logs || [],
            });
            history.push({ role: "assistant", content: lastAnswer });
        } catch (err) {
            if (typing) typing.remove();
            appendMessage(`${t("errorPrefix")}: ${err.message}`, "bot", { error: true });
        } finally {
            if (sendBtn) { sendBtn.disabled = false; sendBtn.classList.remove("loading"); }
            if (msgInput) msgInput.focus();
        }
    });
}

applyLanguage();
