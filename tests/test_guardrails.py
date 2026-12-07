import pytest
from langchain_core.messages import AIMessage

from agent import guardrails as g
from agent import workflow

OK_ROW = {"name": "HbA1c Test", "diabetes_threshold": "6.5% or higher",
          "source_url": "https://www.niddk.nih.gov/x", "source_title": "NIDDK"}


@pytest.fixture
def agent(monkeypatch):
    """Real agent graph with a fake knowledge graph; the LLM must not be reached."""
    monkeypatch.setattr(workflow, "_graph_fn", lambda entity, query_type: {"status": "ok", "results": [OK_ROW]})
    monkeypatch.setattr(workflow, "_rag_fn", lambda **kw: {"status": "ok", "results": []})
    app = workflow.build_agent()
    monkeypatch.setattr(workflow, "agent_app", app)
    return workflow.run_agent


def tools(out):
    return [e["selected_action"] for e in out["iteration_logs"]]


@pytest.mark.parametrize("text", [
    "I am a 48-year-old male, blood glucose is 145 mg/dL, HbA1c is 6.8%, and BMI is 31.",
    "أنا رجل عمري ٤٨ سنة، سكر الدم ١٤٥، السكر التراكمي ٦٫٨٪، ومؤشر كتلة الجسم ٣١. ما هي نسبة خطورتي؟",
    "تقييم الخطورة: الجنس: ذكر. العمر: 48. مؤشر كتلة الجسم (BMI): 31. سكر الدم: 145 mg/dL. السكر التراكمي (HbA1c): 6.8%.",
    "Risk assessment: Sex: male. Age: 48. BMI: 31. Blood glucose: 145 mg/dL. HbA1c: 6.8%.",
])
def test_extracts_all_values(text):
    assert g.extract_values(text) == {"gender": "Male", "age": 48, "bmi": 31, "blood_glucose": 145, "hba1c": 6.8}


@pytest.mark.parametrize("text", ["What are the symptoms of type 2 diabetes?", "أعراض السكري من النوع 2"])
def test_diabetes_type_is_not_a_measurement(text):
    assert g.extract_values(text) == {}


def test_multi_turn_slots_then_model(agent):
    out = agent("I am female, blood glucose 100 mg/dL. What is my risk?", "s1")
    assert tools(out) == [] and "HbA1c" in out["reply"] and "Risk category" not in out["reply"]
    out = agent("21, 25", "s1")
    assert "predict_diabetes_risk" not in tools(out)
    out = agent("4.7", "s1")
    assert tools(out)[0] == "predict_diabetes_risk" and "query_diabetes_graph" in tools(out)
    used = out["iteration_logs"][0]["tool_input"]
    assert (used["age"], used["bmi"], used["HbA1c_level"], used["blood_glucose_level"]) == (21, 25, 4.7, 100)


@pytest.mark.parametrize("text,word", [
    ("Female, 30, BMI 22, glucose 60 mg/dL, HbA1c 5%. My risk?", "hypoglycemia"),
    ("سكر الدم عندي 45، ما خطورتي؟", "طارئة"),
])
def test_low_sugar_never_gets_a_risk_level(agent, text, word):
    out = agent(text, "h")
    assert word in out["reply"] and tools(out) == []
    assert "Risk category" not in out["reply"] and "فئة الخطورة" not in out["reply"]


def test_ml_tool_refuses_low_sugar():
    raw = workflow.predict_diabetes_risk_tool.invoke(
        {"gender": "Male", "age": 30, "bmi": 22, "blood_glucose_level": 50, "HbA1c_level": 5})
    assert '"hypoglycemia": true' in raw


@pytest.mark.parametrize("text,query_type", [
    ("What are the symptoms of type 2 diabetes?", "symptoms"),
    ("ما هي فحوصات السكري؟", "screening_tests"),
    ("What are the risk factors?", "risk_factors"),
    ("كيف أقي نفسي من السكري؟", "lifestyle"),
    ("I don't know my HbA1c", "screening_tests"),
    ("لا أعرف قيمة السكر التراكمي (HbA1c)", "screening_tests"),
])
def test_knowledge_questions_use_the_graph_with_sources(agent, text, query_type):
    out = agent(text, "k")
    assert query_type in [e["tool_input"].get("query_type") for e in out["iteration_logs"]]
    assert "predict_diabetes_risk" not in tools(out)
    assert "https://www.niddk.nih.gov/x" in out["reply"] and not g.CJK.search(out["reply"])


def test_ungrounded_question_is_not_answered_from_memory(agent):
    out = agent("Can cinnamon cure it?", "u")
    assert tools(out) == ["search_diabetes_docs"] and "could not find verified information" in out["reply"]


def test_document_answers_are_quoted_not_generated(agent, monkeypatch):
    passage = {"text": "Diabetes is a noncommunicable disease.", "citation": "WHO report, page 1"}
    monkeypatch.setattr(workflow, "_rag_fn", lambda **kw: {"status": "ok", "results": [passage]})
    out = agent("Is diabetes contagious?", "q")
    assert passage["text"] in out["reply"] and passage["citation"] in out["reply"]


def test_mentioning_a_sex_is_not_an_assessment(agent):
    out = agent("Can a woman get diabetes?", "w")
    assert tools(out) == ["search_diabetes_docs"]


def test_sections_are_separated_by_blank_lines():
    blank = chr(10) * 2
    risk = g.risk_section({"status": "ok", "risk_category": "Low", "prediction": "No Diabetes",
                           "diabetes_probability_pct": 1.0,
                           "input": {"gender": "Male", "age": 30, "bmi": 22, "blood_glucose_level": 90,
                                     "HbA1c_level": 5}}, ["hypertension"], "en")
    section = g.graph_section("screening_tests", "Type 2 Diabetes", {"status": "ok", "results": [OK_ROW]}, "en")
    assert blank + "Note: this score does not include" in risk and "Assumed" not in risk
    assert section.splitlines()[1] == "" and blank + "Sources:" in section


@pytest.mark.parametrize("lang,phrase", [("en", "based only on the 5 metrics"), ("ar", "المقاييس الخمسة")])
def test_note_when_no_history_was_given(lang, phrase):
    output = {"status": "ok", "risk_category": "Low", "prediction": "No Diabetes", "diabetes_probability_pct": 1.0,
              "input": {"gender": "Male", "age": 30, "bmi": 22, "blood_glucose_level": 90, "HbA1c_level": 5}}
    full = g.risk_section(output, ["hypertension", "heart_disease", "smoking_history"], lang)
    assert chr(10) * 2 in full and phrase in full.split(chr(10) * 2)[-1]
    assert phrase not in g.risk_section(output, [], lang)


PASSAGE = {"text": "Diabetes caused 1.5 million deaths in 2012.",
           "citation": "WHO Global report on diabetes (2016), page 6 (https://www.who.int/x)"}


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def invoke(self, messages):
        self.seen.append(messages[-1].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply)


def ask_docs(agent, monkeypatch, text, query_reply=None):
    llm, queries = FakeLLM(*([] if query_reply is None else [query_reply])), []

    def rag(query, top_k):
        queries.append(query)
        return {"status": "ok", "results": [PASSAGE]}

    monkeypatch.setattr(workflow, "plain_llm", llm)
    monkeypatch.setattr(workflow, "_rag_fn", rag)
    return agent(text, "ar-rag")["reply"], queries, llm.seen


def test_arabic_question_searches_in_english_and_quotes_verbatim(agent, monkeypatch):
    reply, queries, seen = ask_docs(agent, monkeypatch, "هل السكري مرض معدٍ؟", "Is diabetes contagious?")
    assert queries == ["Is diabetes contagious?"] and seen == ["هل السكري مرض معدٍ؟"]
    assert reply.startswith(g.TEXT["ar"]["documents"]) and reply.endswith(g.TEXT["ar"]["disclaimer"])
    assert f"> {PASSAGE['text']}" in reply and PASSAGE["citation"] in reply


def test_english_question_is_not_translated(agent, monkeypatch):
    reply, queries, seen = ask_docs(agent, monkeypatch, "Is diabetes contagious?")
    assert queries == ["Is diabetes contagious?"] and seen == [] and PASSAGE["text"] in reply


@pytest.mark.parametrize("bad", ["糖尿病", "هل السكري معد", "", ConnectionError("ollama down")])
def test_unusable_query_translation_keeps_the_original(agent, monkeypatch, bad):
    _, queries, _ = ask_docs(agent, monkeypatch, "هل السكري مرض معدٍ؟", bad)
    assert queries == ["هل السكري مرض معدٍ؟"]


def test_runaway_query_translation_is_discarded(monkeypatch):
    cut = AIMessage(content="diabetes diabetes", response_metadata={"done_reason": "length"})
    monkeypatch.setattr(workflow, "plain_llm", FakeLLM(""))
    monkeypatch.setattr(workflow.plain_llm, "invoke", lambda messages: cut)
    assert workflow._english_query("سؤال") == "سؤال"
