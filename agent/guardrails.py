"""Deterministic parsing, routing and bilingual rendering.

A 3B model cannot be trusted to call tools or to quote numbers, so everything that
matters medically is decided and worded here from tool output only.
"""
import re

FIELDS = ("gender", "age", "bmi", "blood_glucose", "hba1c")
# shortcut: glucose is assumed to be mg/dL; add mmol/L conversion if users need it.
RANGES = {"age": (1, 120), "bmi": (12, 60), "blood_glucose": (20, 600), "hba1c": (3, 15)}
CJK = re.compile(r"[⺀-〿぀-ヿ㐀-鿿가-힯豈-﫿＀-￯]")

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_NUM = r"(\d+(?:\.\d+)?)"
_FEMALE = r"\b(female|woman|girl|أنثى|انثى|امرأة|إمرأة|سيدة|بنت)\b"
_MALE = r"\b(male|man|boy|ذكر|رجل)\b"


def language(text: str, previous: str = "en") -> str:
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    # A bare "4.7" or "21, 25" keeps the conversation's language.
    return "en" if re.search(r"[A-Za-z]{2,}", text) else previous


def _normalize(text: str) -> str:
    t = text.translate(_DIGITS).lower().replace("،", ",").replace("’", "'")
    t = re.sub(r"hb\s?a1c|\ba1c\b|التراكمي|تراكمي", " hbaone ", t)
    return re.sub(r"\(\s*(hbaone|bmi)\s*\)", r" \1 ", t)


def extract_values(text: str, asked: list | None = None) -> dict:
    """Return the patient values stated in `text` (unvalidated numbers)."""
    t = _normalize(text)
    found: dict = {}
    if re.search(_FEMALE, t):
        found["gender"] = "Female"
    elif re.search(_MALE, t):
        found["gender"] = "Male"

    patterns = {
        "age": [rf"(?:\bage[d]?\b|العمر|عمري|عمره|عمرها|عمر)\s*(?:is|:|=|هو)?\s*{_NUM}",
                rf"{_NUM}[\s-]*(?:years?[\s-]*old|yrs?[\s-]*old|y/?o\b|سنة|سنه|عاما?\b)",
                rf"\bi(?: am|'m)\s+{_NUM}\b(?!\s*(?:kg|cm|mg|%|\.))"],
        "bmi": [rf"(?:\bbmi\b|body mass index|مؤشر\s+(?:ال)?كتلة(?:\s+ال?جسم)?)(?:\s+bmi)?[^\d]{{0,15}}?{_NUM}"],
        "hba1c": [rf"hbaone(?:[^\d]{{0,15}}?){_NUM}"],
        "blood_glucose": [
            rf"{_NUM}\s*(?:mg\s*/?\s*dl|ملغ|مجم)",
            rf"(?:glucose|sugar|سكر الدم|سكر|السكر)(?P<gap>[^\d]{{0,25}}?){_NUM}",
        ],
    }
    for field, options in patterns.items():
        for pattern in options:
            for m in re.finditer(pattern, t):
                gap = m.groupdict().get("gap") or ""
                if re.search(r"hbaone|type|نوع|bmi|age|عمر", gap):
                    continue
                found[field] = float(m.group(m.lastindex))
                break
            if field in found:
                break

    # Follow-up such as "4.7" or "male, 21, 25": fill what was asked, in order.
    rest = re.sub(rf"{_FEMALE}|{_MALE}|\b(and|و|years?|سنة|kg/m2)\b|[%,;/\s\-و]", " ", t)
    if asked and re.fullmatch(r"(?:\s*\d+(?:\.\d+)?)+\s*\.?\s*", rest):
        slots = [f for f in asked if f != "gender" and f not in found]
        numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", rest)]
        if len(numbers) <= len(slots):
            found.update(zip(slots, numbers))
    return found


def validate(values: dict) -> tuple[dict, list]:
    """Split into (usable values, names of out-of-range fields)."""
    good, bad = {}, []
    for k, v in values.items():
        if k == "gender":
            good[k] = v
        elif k == "blood_glucose" and 0 < v < RANGES[k][0]:
            good[k] = v  # kept so the low-sugar guard can react
        elif RANGES[k][0] <= v <= RANGES[k][1]:
            good[k] = int(v) if k == "age" else v
        else:
            bad.append(k)
    return good, bad


def extract_history(text: str) -> dict:
    """Optional model inputs: hypertension, heart_disease, smoking_history."""
    t = text.lower()
    found = {}
    negation = r"(\bno\b|\bnot\b|without|don'?t have|never had|لا |بدون|ليس|ما عندي|مش )"
    for key, term in (("hypertension", r"hypertension|high blood pressure|ضغط"),
                      ("heart_disease", r"heart disease|مرض (?:في )?القلب|أمراض القلب|امراض القلب")):
        m = re.search(term, t)
        if m:
            found[key] = 0 if re.search(negation, t[max(0, m.start() - 35):m.start()]) else 1
    if re.search(r"never smoked|non-?smoker|(don'?t|do not) smoke|لا أدخن|لا ادخن|غير مدخن", t):
        found["smoking_history"] = "never"
    elif re.search(r"quit smoking|former smoker|ex-smoker|used to smoke|أقلعت|اقلعت|مدخن سابق", t):
        found["smoking_history"] = "former"
    elif re.search(r"i smoke|i am a smoker|i'm a smoker|current smoker|أنا مدخن|انا مدخن|أدخن", t):
        found["smoking_history"] = "current"
    return found


def unknown_hba1c(text: str, asked: list | None = None) -> bool:
    t = _normalize(text)
    dont = r"(don'?t know|do not know|not sure|unknown|لا أعرف|لا اعرف|مش عارف|لا أعلم|لا اعلم)"
    if re.search(rf"{dont}[^.\n]{{0,30}}hbaone|hbaone[^.\n]{{0,20}}{dont}", t):
        return True
    return asked == ["hba1c"] and bool(re.search(dont, t))


def graph_intents(text: str) -> list[str]:
    t = text.lower()
    checks = {
        "symptoms": r"symptom|\bsigns?\b|thirst|urinat|أعراض|اعراض|عرض|عطش|تبول",
        "screening_tests": r"\btests?\b|screen|diagnos|threshold|fasting|hba1c|a1c|ogtt|فحص|فحوص|تحليل|تحاليل|اختبار|تشخيص|التراكمي|الصائم",
        "risk_factors": r"risk factors?|causes?\b|who is at risk|عوامل|أسباب|اسباب",
        "lifestyle": r"prevent|avoid|\bdiet|exercise|lifestyle|delay|وقاية|الوقاية|أقي|اقي|أتجنب|اتجنب|تغذية|رياضة|حمية|نمط الحياة",
        "complications": r"complication|مضاعفات",
        "medications": r"medication|medicine|\bdrugs?\b|treat|metformin|insulin|دواء|أدوية|ادوية|علاج|أنسولين|انسولين|ميتفورمين",
    }
    return [name for name, pattern in checks.items() if re.search(pattern, t)]


def graph_entity(text: str) -> str:
    t = text.lower()
    if re.search(r"gestational|pregnan|حمل|الحامل", t):
        return "Gestational Diabetes"
    if re.search(r"type\s*(1|one|i)\b|النوع (الأول|الاول|1|١)", t):
        return "Type 1 Diabetes"
    if re.search(r"pre-?diabet|ما قبل (ال)?سكري", t):
        return "Prediabetes"
    return "Type 2 Diabetes"


def wants_risk(text: str) -> bool:
    t = re.sub(r"risk factors?|عوامل (ال)?(خطر|خطورة)", " ", text.lower())
    return bool(re.search(r"my risk|risk assessment|assess|am i at risk|do i have diabetes|"
                          r"خطورتي|تقييم|نسبة (ال)?خطر|هل أنا مصاب|هل عندي سكري", t))


def mentions_low_sugar(text: str) -> bool:
    return bool(re.search(r"hypoglyc|low blood sugar|low sugar|هبوط|انخفاض (ال)?سكر|نقص (ال)?سكر",
                          text.lower()))


def is_greeting(text: str) -> bool:
    return bool(re.fullmatch(r"\W*(hi|hello|hey|thanks|thank you|good (morning|evening)|"
                             r"مرحبا|أهلا|اهلا|السلام عليكم|شكرا|شكراً|صباح الخير|مساء الخير)\W*",
                             text.strip().lower()))


# ---------------------------------------------------------------- wording

TEXT = {
    "en": {
        "hypo": "⚠️ **Low blood sugar (hypoglycemia): {v} mg/dL is below 70 mg/dL.** This needs urgent medical attention. If you are awake and able to swallow, take fast-acting sugar (for example juice or glucose tablets) and recheck. Contact a doctor or emergency services now. I will not give a diabetes risk level for this reading.",
        "hypo_severe": "🚨 **Severe hypoglycemia: {v} mg/dL is below 54 mg/dL. This is an emergency. Call emergency services now.** If the person is confused, fainting or cannot swallow, do not give food or drink by mouth. I will not give a diabetes risk level for this reading.",
        "hypo_unit": "If you meant mmol/L, tell me the value in mg/dL instead.",
        "hypo_general": "⚠️ Low blood sugar (below 70 mg/dL, and especially below 54 mg/dL) needs urgent medical attention. If there is confusion, fainting or a seizure, call emergency services now.",
        "ask": "To run the risk assessment I still need: {fields}. I will not estimate a risk without them.",
        "bad": "These values are outside the accepted range, please check them: {fields}.",
        "no_hba1c": "Without your HbA1c I will not calculate a risk score. You can get one of the screening tests below.",
        "risk_title": "### Risk assessment (ML model)",
        "risk": "- Risk category: **{cat}**\n- Estimated diabetes probability: **{prob}%**\n- Model prediction: {pred}\n- Values used: {used}",
        "basis": "Note: this score is based only on the 5 metrics you entered, without medical history such as hypertension, heart disease or smoking status.",
        "basis_partial": "Note: this score does not include medical history you did not give: {items}.",
        "ml_error": "The risk model could not run, so I am not giving a risk level. ({error})",
        "graph_error": "The knowledge graph is unavailable right now, so I cannot give verified information on this.",
        "empty": "I have no verified data on this in the knowledge graph. Please ask a healthcare professional.",
        "no_info": "I could not find verified information to answer that. Ask me about diabetes symptoms, screening tests, risk factors or prevention, or use the quick risk assessment.",
        "documents": "Quoted from the reference documents (check that it answers your question):",
        "sources": "Sources",
        "disclaimer": "_Educational information only, not a medical diagnosis._",
        "titles": {"symptoms": "Possible symptoms", "screening_tests": "Screening tests", "biomarkers": "Diagnostic thresholds",
                   "risk_factors": "Risk factors", "lifestyle": "Prevention or delay", "complications": "Complications", "medications": "Medications"},
        "fields": {"gender": "biological sex (male/female)", "age": "age", "bmi": "BMI", "blood_glucose": "blood glucose (mg/dL)", "hba1c": "HbA1c (%)"},
        "ranges": "normal {normal} · prediabetes {pre} · diabetes {dia}",
    },
    "ar": {
        "hypo": "⚠️ **هبوط سكر الدم: القراءة {v} mg/dL أقل من 70.** هذه حالة تحتاج إلى رعاية طبية عاجلة. إذا كنت واعياً وقادراً على البلع فتناول سكراً سريع المفعول (مثل العصير أو أقراص الجلوكوز) ثم أعد القياس، واتصل بالطبيب أو الإسعاف الآن. لن أعطي تقييماً لخطورة السكري بناءً على هذه القراءة.",
        "hypo_severe": "🚨 **هبوط شديد في سكر الدم: القراءة {v} mg/dL أقل من 54. هذه حالة طارئة، اتصل بالإسعاف الآن.** إذا كان المصاب مشوش الوعي أو فاقداً له أو لا يستطيع البلع فلا تعطه طعاماً أو شراباً بالفم. لن أعطي تقييماً لخطورة السكري بناءً على هذه القراءة.",
        "hypo_unit": "إذا كنت تقصد وحدة mmol/L فأرسل القيمة بوحدة mg/dL.",
        "hypo_general": "⚠️ هبوط سكر الدم (أقل من 70 mg/dL، وخصوصاً أقل من 54) يحتاج إلى رعاية طبية عاجلة. عند تشوش الوعي أو الإغماء أو التشنج اتصل بالإسعاف فوراً.",
        "ask": "لإجراء تقييم الخطورة ما زلت أحتاج إلى: {fields}. لن أقدّر الخطورة بدون هذه القيم.",
        "bad": "هذه القيم خارج النطاق المقبول، يرجى مراجعتها: {fields}.",
        "no_hba1c": "بدون قيمة السكر التراكمي (HbA1c) لن أحسب درجة الخطورة. يمكنك إجراء أحد فحوصات الكشف التالية.",
        "risk_title": "### تقييم الخطورة (نموذج التعلم الآلي)",
        "risk": "- فئة الخطورة: **{cat}**\n- الاحتمال التقديري للإصابة بالسكري: **{prob}%**\n- توقع النموذج: {pred}\n- القيم المستخدمة: {used}",
        "basis": "ملاحظة: تعتمد هذه الدرجة على المقاييس الخمسة التي أدخلتها فقط، دون التاريخ المرضي مثل ارتفاع ضغط الدم أو أمراض القلب أو حالة التدخين.",
        "basis_partial": "ملاحظة: لا تشمل هذه الدرجة التاريخ المرضي الذي لم تذكره: {items}.",
        "ml_error": "تعذّر تشغيل نموذج التقييم، لذلك لن أعطي مستوى خطورة. ({error})",
        "graph_error": "قاعدة المعرفة غير متاحة حالياً، لذلك لا أستطيع تقديم معلومات موثقة حول هذا.",
        "empty": "لا توجد لدي بيانات موثقة حول هذا في قاعدة المعرفة. يرجى استشارة مختص صحي.",
        "no_info": "لم أجد معلومات موثقة للإجابة عن هذا السؤال. اسألني عن أعراض السكري أو فحوصات الكشف أو عوامل الخطر أو الوقاية، أو استخدم التقييم السريع.",
        "documents": "مقتطفات حرفية من الوثائق المرجعية بالإنجليزية (تأكد أنها تجيب عن سؤالك):",
        "sources": "المصادر",
        "disclaimer": "_معلومات تعليمية فقط وليست تشخيصاً طبياً._",
        "titles": {"symptoms": "أعراض محتملة", "screening_tests": "فحوصات الكشف", "biomarkers": "حدود التشخيص",
                   "risk_factors": "عوامل الخطر", "lifestyle": "الوقاية أو تأخير الإصابة", "complications": "المضاعفات", "medications": "الأدوية"},
        "fields": {"gender": "الجنس (ذكر/أنثى)", "age": "العمر", "bmi": "مؤشر كتلة الجسم (BMI)", "blood_glucose": "سكر الدم (mg/dL)", "hba1c": "السكر التراكمي (HbA1c %)"},
        "ranges": "الطبيعي {normal} · ما قبل السكري {pre} · السكري {dia}",
    },
}

# One note per section; mirrors the qualifications stored in the graph.
NOTES = {
    "symptoms": ("These are possible symptoms of high blood sugar. They are not specific to any type of diabetes and do not diagnose it; blood tests are needed. Type 2 diabetes often has no noticeable symptoms.",
                 "هذه أعراض محتملة لارتفاع سكر الدم، وليست خاصة بنوع معين من السكري ولا تكفي للتشخيص، فالتشخيص يتطلب تحاليل دم. وغالباً لا تظهر أعراض ملحوظة للنوع الثاني."),
    "screening_tests": ("A single result is not a diagnosis; it must be confirmed.", "نتيجة واحدة لا تكفي للتشخيص ويجب تأكيدها."),
    "biomarkers": ("Diagnosis needs two abnormal results.", "يتطلب التشخيص نتيجتين غير طبيعيتين."),
    "risk_factors": ("A risk factor does not mean you have or will get diabetes. Race and ethnicity are population-level associations, not causes.",
                     "وجود عامل خطر لا يعني أنك مصاب أو ستصاب بالسكري. والعِرق ارتباط على مستوى المجموعات وليس سبباً."),
    "lifestyle": ("These help prevent or delay onset; they are not a treatment for existing diabetes.",
                  "تساعد هذه الخطوات على الوقاية أو تأخير الإصابة، وليست علاجاً للسكري الموجود."),
}

AR_NAMES = {
    "Type 2 Diabetes": "السكري من النوع الثاني", "Type 1 Diabetes": "السكري من النوع الأول",
    "Prediabetes": "ما قبل السكري", "Gestational Diabetes": "سكري الحمل",
    "Increased Urination": "كثرة التبول", "Increased Thirst": "زيادة العطش", "Unexplained Weight Loss": "فقدان وزن غير مبرر",
    "Overweight or Obesity": "زيادة الوزن أو السمنة", "Age 45 or Older": "العمر 45 سنة فأكثر",
    "Family History of Type 2 Diabetes": "إصابة أحد الوالدين أو الإخوة بالنوع الثاني",
    "Family History of Type 1 Diabetes": "إصابة أحد الوالدين أو الإخوة بالنوع الأول",
    "Child, Teen or Young Adult Age": "مرحلة الطفولة أو المراهقة أو الشباب",
    "Physical Activity Fewer Than 3 Times a Week": "النشاط البدني أقل من 3 مرات أسبوعياً",
    "History of Gestational Diabetes": "إصابة سابقة بسكري الحمل", "Birth of a Baby Over 9 Pounds": "ولادة طفل يزيد وزنه على 4 كغ تقريباً (9 أرطال)",
    "Non-Alcoholic Fatty Liver Disease": "الكبد الدهني غير الكحولي (قد يزيد الخطر)",
    "Higher-Risk Race or Ethnicity Groups": "الانتماء إلى مجموعات عرقية تذكر CDC أنها أعلى خطراً",
    "Age Over 25": "العمر فوق 25 سنة", "Polycystic Ovary Syndrome": "متلازمة تكيس المبايض",
    "Weight Loss": "إنقاص الوزن عند وجود زيادة فيه", "Healthy Diet": "اتباع نظام غذائي صحي", "Regular Physical Activity": "النشاط البدني المنتظم",
    "HbA1c Test": "تحليل السكر التراكمي (HbA1c)", "Fasting Plasma Glucose Test": "تحليل سكر الصائم",
    "Oral Glucose Tolerance Test (OGTT)": "اختبار تحمّل الجلوكوز (OGTT)", "Random Plasma Glucose Test": "تحليل السكر العشوائي",
    "Glucose Challenge Test": "اختبار تحدي الجلوكوز", "HbA1c": "السكر التراكمي (HbA1c)", "Fasting Plasma Glucose": "سكر الصائم",
    "2-Hour Plasma Glucose (OGTT)": "سكر الدم بعد ساعتين (OGTT)", "Random Plasma Glucose": "السكر العشوائي",
}
_AR_VALUES = (("only with classic symptoms of hyperglycemia", "فقط مع أعراض ارتفاع السكر الواضحة"), ("at 2 hours", "بعد ساعتين"),
              ("or higher", "أو أعلى"), ("or below", "أو أقل"), ("Below", "أقل من"))
_AR_ML = {"Low": "منخفضة", "Moderate": "متوسطة", "High": "مرتفعة", "Diabetes": "سكري", "No Diabetes": "لا يوجد سكري"}


def _name(value: str, lang: str) -> str:
    return AR_NAMES.get(value, value) if lang == "ar" else value


def _value(value, lang: str) -> str:
    text = str(value or "—")
    if lang == "ar":
        for en, ar in _AR_VALUES:
            text = text.replace(en, ar)
    return text


def graph_section(query_type: str, entity: str, output: dict, lang: str) -> str:
    t = TEXT[lang]
    head = f"### {t['titles'][query_type]} — {_name(entity, lang)}\n"
    if output.get("status") != "ok":
        return f"{head}\n{t['graph_error']}"
    rows = output.get("results") or []
    if not rows:
        return f"{head}\n{t['empty']}"
    lines, sources, seen = [head], {}, set()
    for row in rows:
        name = row.get("name", "")
        if row.get("source_url"):
            sources[row["source_url"]] = row.get("source_title") or row["source_url"]
        if name in seen:
            continue
        seen.add(name)
        line = f"- {_name(name, lang)}"
        if query_type == "screening_tests" and row.get("diabetes_threshold"):
            line += ": " + t["ranges"].format(normal=_value(row.get("normal_range"), lang),
                                              pre=_value(row.get("prediabetes_range"), lang),
                                              dia=_value(row.get("diabetes_threshold"), lang))
        elif query_type == "biomarkers":
            line += f": {_value(row.get('threshold'), lang)}"
        lines.append(line)
    if query_type in NOTES:
        lines.append("\n" + NOTES[query_type][lang == "ar"])
    lines.append(f"\n{t['sources']}:")
    lines += [f"- {title}: {url}" for url, title in sources.items()]
    return "\n".join(lines)


def risk_section(output: dict, assumed: list, lang: str) -> str:
    t = TEXT[lang]
    if output.get("status") != "ok":
        return t["ml_error"].format(error=output.get("error", "unknown error"))
    used = output.get("input", {})
    shown = (f"{used.get('gender')}, {t['fields']['age']} {used.get('age'):g}, BMI {used.get('bmi'):g}, "
             f"{used.get('blood_glucose_level'):g} mg/dL, HbA1c {used.get('HbA1c_level'):g}%")
    cat, pred = output["risk_category"], output["prediction"]
    if lang == "ar":
        shown = shown.replace("Female", "أنثى").replace("Male", "ذكر")
        cat, pred = _AR_ML.get(cat, cat), _AR_ML.get(pred, pred)
    text = t["risk_title"] + "\n\n" + t["risk"].format(cat=cat, prob=output["diabetes_probability_pct"], pred=pred, used=shown)
    if len(assumed) == 3:
        text += "\n\n" + t["basis"]
    elif assumed:  # part of the history was given and used, so "5 metrics only" would be false
        words = {"hypertension": ("hypertension", "ارتفاع ضغط الدم"), "heart_disease": ("heart disease", "أمراض القلب"),
                 "smoking_history": ("smoking status", "حالة التدخين")}
        items = ("، " if lang == "ar" else ", ").join(words[a][lang == "ar"] for a in assumed)
        text += "\n\n" + t["basis_partial"].format(items=items)
    return text


def document_section(results: list, lang: str) -> str:
    lines = [TEXT[lang]["documents"]]
    for r in results[:2]:
        passage = " ".join(r.get("text", "").split())
        if len(passage) > 500:
            passage = passage[:500].rsplit(" ", 1)[0] + " …"
        lines.append(f"> {passage}\n— {r.get('citation', '')}")
    return "\n\n".join(lines)


def hypo_message(glucose: float, lang: str) -> str:
    t = TEXT[lang]
    msg = t["hypo_severe" if glucose < 54 else "hypo"].format(v=f"{glucose:g}")
    return msg + (" " + t["hypo_unit"] if glucose < RANGES["blood_glucose"][0] else "")


def field_list(names: list, lang: str) -> str:
    return ("، " if lang == "ar" else ", ").join(TEXT[lang]["fields"][n] for n in names)
