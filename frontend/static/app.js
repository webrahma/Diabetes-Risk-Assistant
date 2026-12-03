const $ = (id) => document.getElementById(id);

const API_BASE =
    window.location.origin &&
        window.location.origin.startsWith("http") &&
        window.location.port === "8000"
        ? ""
        : "http://127.0.0.1:8000";

let history = [];
let imageBase64 = "";
let cameraStream = null;
let lastAnswer = "";
let recorder = null;
let audioChunks = [];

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
        welcome: "Hello! Ask about diabetes symptoms, screening tests, or prevention. Share your age, fasting blood glucose, and BMI to get an AI-powered diabetes risk assessment.",
        s1: "My age is 48, fasting glucose is 145, and BMI is 31. What is my risk?",
        s2: "What are the early symptoms of Type 2 diabetes?",
        s3: "What is the difference between HbA1c and fasting blood sugar?",
        s4: "How can I prevent Type 2 diabetes through diet and exercise?",
        liveCamera: "Live Camera",
        close: "Close",
        capture: "Capture Photo",
        imageAttached: "Image attached",
        imageHint: "Will be included with your next message",
        remove: "Remove",
        attach: "Attach Image",
        camera: "Camera",
        mic: "Mic",
        stop: "Stop",
        listen: "Listen",
        placeholder: "Ask about diabetes risk, symptoms, or share glucose, BMI & age...",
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
        badImage: "Please select a PNG, JPG, or WEBP image.",
        noCamera: "Could not access camera.",
        askFirst: "Ask a question first.",
        noTTS: "Speech synthesis is not supported in this browser.",
        voiceRecorded: "Voice clip recorded locally. Please type or clarify your question in the text box.",
        noMic: "Microphone access denied or unavailable.",
        switchLang: "التبديل إلى العربية",
    },
    ar: {
        brandName: "ديابيتس كير",
        subtitle: "خبير تقييم مخاطر السكري والرعاية الصحية",
        noticeTitle: "تنبيه طبي:",
        noticeBody: "تقييم ذكي لمخاطر السكري وإرشادات عامة فقط — ولا يغني عن التشخيص الطبي أو وصف الأدوية. اطلب الرعاية الطارئة فوراً عند الأعراض الحادة (هبوط أو ارتفاع حاد في السكر، تشوش الوعي، ألم الصدر، أو ضيق التنفس).",
        assistantName: "خبير مخاطر السكري",
        assistantMeta: "وكيل ذكي متعدد الأدوات · ML و Neo4j و RAG",
        you: "أنت",
        welcome: "أهلاً بك! اسأل عن أعراض السكري، التحاليل، أو طرق الوقاية. شاركني عمرك ومستوى السكر الصائم ومؤشر كتلة الجسم (BMI) لتقييم مستوى الخطورة.",
        s1: "عمري ٤٨، السكر الصائم ١٤٥، ومؤشر كتلة الجسم ٣١. ما هي نسبة خطورتي؟",
        s2: "ما هي الأعراض المبكرة لمرض السكري من النوع الثاني؟",
        s3: "ما الفرق بين تحليل السكر التراكمي (HbA1c) والسكر الصائم؟",
        s4: "كيف أقي نفسي من السكري عبر التغذية والرياضة؟",
        liveCamera: "الكاميرا المباشرة",
        close: "إغلاق",
        capture: "التقاط صورة",
        imageAttached: "تم إرفاق صورة",
        imageHint: "سيتم إرسالها مع رسالتك القادمة",
        remove: "حذف",
        attach: "إرفاق صورة",
        camera: "الكاميرا",
        mic: "الميكروفون",
        stop: "إيقاف",
        listen: "استماع",
        placeholder: "اسأل عن السكري أو الأعراض، أو أدخل السكر الصائم وBMI والعمر...",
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
        badImage: "يرجى اختيار صورة بصيغة PNG أو JPG أو WEBP.",
        noCamera: "تعذر الوصول إلى الكاميرا.",
        askFirst: "اسأل سؤالاً أولاً.",
        noTTS: "المتصفح لا يدعم القراءة الصوتية.",
        voiceRecorded: "تم تسجيل المقطع الصوتي محلياً. يرجى كتابة سؤالك أو توضيحه في مربع النص.",
        noMic: "تم رفض الوصول إلى الميكروفون أو أنه غير متاح.",
        switchLang: "Switch to English",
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
    const micLabel = $("micLabel");
    if (micLabel && recorder && recorder.state === "recording") micLabel.textContent = t("stop");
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

    if (opts.image) {
        const img = document.createElement("img");
        img.className = "msg-img";
        img.src = opts.image;
        img.alt = t("imageAttached");
        card.appendChild(img);
    }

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

/* ================= Image ================= */
function setImagePreview(dataUrl) {
    imageBase64 = dataUrl || "";
    const box = $("imagePreviewBox");
    const img = $("previewImg");
    if (!box || !img) return;

    if (imageBase64) {
        img.src = imageBase64;
        box.classList.remove("hidden");
    } else {
        img.removeAttribute("src");
        box.classList.add("hidden");
    }
}

const imageInput = $("image");
if (imageInput) {
    imageInput.addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const allowed = ["image/png", "image/jpeg", "image/webp"];
        if (!allowed.includes(file.type)) {
            alert(t("badImage"));
            return;
        }
        const reader = new FileReader();
        reader.onload = () => {
            if (typeof reader.result === "string") {
                setImagePreview(reader.result);
            }
        };
        reader.readAsDataURL(file);
    });
}

const removeBtn = $("remove");
if (removeBtn) {
    removeBtn.onclick = () => {
        if (imageInput) imageInput.value = "";
        setImagePreview("");
    };
}

/* ================= Camera ================= */
const cameraBtn = $("camera");
const closeCameraBtn = $("closeCamera");
const snapBtn = $("snap");

function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach((tr) => tr.stop());
        cameraStream = null;
    }
    const box = $("cameraBox");
    if (box) box.classList.add("hidden");
}

if (cameraBtn) {
    cameraBtn.onclick = async () => {
        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
            const video = $("video");
            const box = $("cameraBox");
            if (video) video.srcObject = cameraStream;
            if (box) box.classList.remove("hidden");
        } catch {
            alert(t("noCamera"));
        }
    };
}

if (closeCameraBtn) {
    closeCameraBtn.onclick = stopCamera;
}

if (snapBtn) {
    snapBtn.onclick = () => {
        const video = $("video");
        const canvas = $("canvas");
        if (!video || !canvas) return;
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        setImagePreview(canvas.toDataURL("image/jpeg", 0.85));
        stopCamera();
    };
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

/* ================= Microphone ================= */
const micBtn = $("mic");
if (micBtn) {
    micBtn.onclick = async () => {
        const micLabel = $("micLabel");
        if (recorder && recorder.state === "recording") {
            recorder.stop();
            micBtn.classList.remove("recording");
            if (micLabel) micLabel.textContent = t("mic");
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            audioChunks = [];
            recorder = new MediaRecorder(stream);
            recorder.ondataavailable = (ev) => {
                if (ev.data.size > 0) audioChunks.push(ev.data);
            };
            recorder.onstop = () => {
                stream.getTracks().forEach((tr) => tr.stop());
                alert(t("voiceRecorded"));
            };
            recorder.start();
            micBtn.classList.add("recording");
            if (micLabel) micLabel.textContent = t("stop");
        } catch {
            alert(t("noMic"));
        }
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

/* ================= Submit chat message ================= */
const chatForm = $("chatForm");
if (chatForm) {
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const msgInput = $("message");
        const sendBtn = $("sendBtn");
        const messageText = msgInput ? msgInput.value.trim() : "";
        if (!messageText) return;

        appendMessage(messageText, "user", { image: imageBase64 || undefined });
        history.push({ role: "user", content: messageText });
        if (msgInput) msgInput.value = "";
        if (sendBtn) { sendBtn.disabled = true; sendBtn.classList.add("loading"); }
        $("suggestions")?.remove();

        const typing = showTyping();

        try {
            const res = await fetch(`${API_BASE}/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: messageText }),
            });

            let data = {};
            try { data = await res.json(); } catch { /* non-JSON response */ }
            if (!res.ok) {
                throw new Error(data.detail || t("requestFailed"));
            }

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
            if (imageInput) imageInput.value = "";
            setImagePreview("");
            if (msgInput) msgInput.focus();
        }
    });
}

applyLanguage();
