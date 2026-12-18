"""
AI Mock Interview Agent  (Streamlit + free LLM: Groq | Gemini | Ollama)

Flow:
  Resume (PDF) + Role + Difficulty
        |
        v
  [1] LLM generates a question  ---> shown to you
        |
        v
  [2] You answer (type OR speak -> Whisper transcribes)
        |
        v
  [3] LLM evaluates (score, missed points, model answer, weak topic)
        |
        v
  repeat N times --> [4] Final report (weak topics + download)
"""

import hashlib
import json
import re
import tempfile
from collections import Counter

import streamlit as st
from openai import OpenAI  # Groq, Gemini aur Ollama teeno isi library se chalte hain
from pypdf import PdfReader

# Free providers. Model names kabhi-kabhi badalte hain, isliye sidebar mein editable hain.
PROVIDERS = {
    "Groq (free, fast)": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "needs_key": True,
        "key_help": "console.groq.com se free key milti hai",
    },
    "Google Gemini (free)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
        "needs_key": True,
        "key_help": "aistudio.google.com se free key milti hai",
    },
    "Ollama (laptop pe local, 100% free)": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1:8b",
        "needs_key": False,
        "key_help": "Key ki zaroorat nahi",
    },
}

ROLES = {
    "Automation Tester (Selenium)": "Selenium WebDriver, locators/XPath, waits, POM, TestNG/JUnit, Maven, Jenkins, framework design, API testing",
    "Manual Tester": "test cases, test design techniques, bug life cycle, STLC/SDLC, regression, UAT, Jira",
    "SDET": "test automation frameworks, CI/CD, API automation (RestAssured), coding, design patterns, performance testing",
    "Java Developer": "Core Java, OOP, collections, multithreading, Java 8+, Spring Boot, Hibernate, SQL, REST",
    "Python Developer": "Python core, OOP, decorators/generators, Django/Flask/FastAPI, pandas, testing, SQL",
    "Full Stack Developer": "HTML/CSS/JS, React, Node/Java/Python backend, REST, databases, deployment",
    "Frontend Developer (React)": "JavaScript, React hooks, state management, performance, CSS, testing",
    "Backend Developer": "APIs, databases, caching, authentication, system design basics, scalability",
    "Data Analyst": "SQL, Excel, Python/pandas, visualization, statistics, business case questions",
    "DevOps Engineer": "Linux, Docker, Kubernetes, CI/CD, Terraform, cloud (AWS/Azure), monitoring",
}

DIFFICULTY = ["Fresher (0-1 yr)", "Junior (1-3 yrs)", "Mid (3-5 yrs)", "Senior (5+ yrs)"]


# ---------------------------------------------------------------- helpers
def read_resume(file) -> str:
    """PDF ya TXT resume se text nikalta hai."""
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
    return file.read().decode("utf-8", errors="ignore").strip()


def ask_llm(system: str, user: str, max_tokens: int = 900) -> str:
    s = st.session_state
    cfg = PROVIDERS[s.provider]
    client = OpenAI(base_url=cfg["base_url"], api_key=s.api_key or "ollama")
    try:
        resp = client.chat.completions.create(
            model=s.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
    except Exception as e:  # asli wajah screen pe dikhao (Streamlit cloud error chhupa deta hai)
        detail = getattr(e, "message", None) or str(e)
        st.error(f"AI provider error ({type(e).__name__}): {detail}\n\n"
                 f"Provider: {s.provider} | Model: {s.model}\n\n"
                 "Sidebar mein sahi model chuno, aur API key check karo.")
        st.stop()
    return resp.choices[0].message.content.strip()


@st.cache_data(ttl=600, show_spinner=False)
def list_models(provider: str, api_key: str) -> list:
    """Provider se asli available model names mangta hai (404 'model not found' se bachne ke liye)."""
    cfg = PROVIDERS[provider]
    try:
        client = OpenAI(base_url=cfg["base_url"], api_key=api_key or "ollama")
        ids = [m.id.replace("models/", "") for m in client.models.list().data]
    except Exception:
        return []
    skip = ("whisper", "guard", "tts", "embed", "orpheus", "playai", "imagen", "veo", "aqa", "vision-preview")
    return sorted(i for i in ids if not any(k in i.lower() for k in skip))


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


@st.cache_resource(show_spinner="Whisper model load ho raha hai (pehli baar thoda time lagega)...")
def load_whisper():
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8")


def transcribe(audio_bytes: bytes) -> str:
    s = st.session_state
    # Groq select hai to free cloud Whisper (halka, deploy ke liye best)
    if s.provider.startswith("Groq") and s.api_key:
        client = OpenAI(base_url=PROVIDERS[s.provider]["base_url"], api_key=s.api_key)
        res = client.audio.transcriptions.create(
            model="whisper-large-v3-turbo", file=("answer.wav", audio_bytes), language="en"
        )
        return res.text.strip()
    # Warna laptop pe local Whisper (optional: pip install faster-whisper)
    try:
        model = load_whisper()
    except ImportError:
        raise RuntimeError("Voice ke liye Groq provider choose karo, ya 'pip install faster-whisper' chalao")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        segments, _ = model.transcribe(tmp.name, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


# ---------------------------------------------------------------- LLM steps
def generate_question() -> str:
    s = st.session_state
    asked = "\n".join(f"- {r['question']}" for r in s.results) or "None yet"
    system = (
        "You are a strict but fair interviewer conducting a real job interview. "
        "Ask exactly ONE question at a time. Do not give hints or answers. "
        "Output only the question text, nothing else."
    )
    user = f"""Role: {s.role}
Focus areas: {ROLES[s.role]}
Candidate level: {s.level}
Question number: {len(s.results) + 1} of {s.total_q}

Candidate resume:
\"\"\"{s.resume_text[:6000] or 'Not provided'}\"\"\"

Already asked (do not repeat):
{asked}

Rules:
- If a resume is given, make about half of the questions specific to the resume
  (projects, tools, claims) and the rest core technical questions for the role.
- Match the difficulty to the candidate level.
- Occasionally ask a follow-up style or scenario question ("what will you do if...")."""
    return ask_llm(system, user, max_tokens=300)


def evaluate_answer(question: str, answer: str) -> dict:
    s = st.session_state
    system = "You are an expert interviewer and coach. Reply with valid JSON only."
    user = f"""Role: {s.role}  |  Level: {s.level}

Question: {question}
Candidate answer: {answer or '(no answer)'}

Return JSON with exactly these keys:
{{
  "score": <integer 0-10>,
  "strengths": "<what was good, 1-2 lines>",
  "missed": "<important points the candidate missed, 1-3 lines>",
  "model_answer": "<a strong, concise sample answer a good candidate would give>",
  "weak_topic": "<2-4 word topic name to revise, e.g. 'Explicit vs Implicit Wait'>"
}}
Be honest. A vague or empty answer must get a low score."""
    try:
        data = extract_json(ask_llm(system, user, max_tokens=900))
        data["score"] = int(data.get("score", 0))
        return data
    except Exception:
        return {"score": 0, "strengths": "-", "missed": "Evaluation parse nahi ho paya, dobara try karo.",
                "model_answer": "-", "weak_topic": "Unknown"}


def final_summary() -> str:
    s = st.session_state
    lines = "\n".join(f"Q{i+1} ({r['score']}/10): {r['question']}" for i, r in enumerate(s.results))
    system = "You are a career coach. Write in simple Hinglish (Hindi in Roman script). Be concise and practical."
    user = f"""Role: {s.role}, level: {s.level}.
Interview results:
{lines}

Give: 1) overall readiness in 2 lines, 2) top 3 strengths, 3) top 3 things to improve,
4) a 3-day revision plan."""
    return ask_llm(system, user, max_tokens=800)


# ---------------------------------------------------------------- state
def init_state():
    defaults = dict(
        provider=list(PROVIDERS)[0], model=list(PROVIDERS.values())[0]["model"],
        api_key="", resume_text="", started=False, finished=False, results=[],
        current_q="", total_q=5, role=list(ROLES)[0], level=DIFFICULTY[0],
        draft="", clear_draft=False, last_audio="", audio_n=0, summary="",
    )
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_interview():
    for k in ("started", "finished", "results", "current_q", "draft", "last_audio", "summary"):
        st.session_state[k] = [] if k == "results" else ("" if k in ("current_q", "draft", "last_audio", "summary") else False)


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="AI Mock Interview Agent", page_icon="🎤", layout="wide")
init_state()
s = st.session_state

with st.sidebar:
    st.header("⚙️ Setup")
    prev = s.provider
    s.provider = st.selectbox("AI provider (sab free)", list(PROVIDERS), index=list(PROVIDERS).index(s.provider))
    if s.provider != prev:  # provider badla to uska default model set karo
        s.model = PROVIDERS[s.provider]["model"]
        st.rerun()
    if PROVIDERS[s.provider]["needs_key"]:
        s.api_key = st.text_input("API key", value=s.api_key, type="password",
                                  help=PROVIDERS[s.provider]["key_help"])
    else:
        st.caption(PROVIDERS[s.provider]["key_help"] + ". Ollama app chalu rakhna.")
    # Key aane ke baad provider ke asli models ki list dikhao
    avail = list_models(s.provider, s.api_key) if (s.api_key or not PROVIDERS[s.provider]["needs_key"]) else []
    if avail:
        if s.model not in avail:
            s.model = avail[0]
        s.model = st.selectbox("Model (provider ki live list)", avail, index=avail.index(s.model))
    else:
        s.model = st.text_input("Model", value=s.model,
                                help="Key daalne ke baad yahan available models ki list aa jayegi")
    s.role = st.selectbox("Interview role", list(ROLES), index=list(ROLES).index(s.role), disabled=s.started)
    s.level = st.selectbox("Level", DIFFICULTY, index=DIFFICULTY.index(s.level), disabled=s.started)
    s.total_q = st.slider("Questions", 3, 15, s.total_q, disabled=s.started)
    up = st.file_uploader("Resume (PDF/TXT)", type=["pdf", "txt"], disabled=s.started)
    if up is not None and not s.started:
        s.resume_text = read_resume(up)
        st.success(f"Resume padh liya ({len(s.resume_text)} characters)")
    if st.button("🔄 Naya interview", use_container_width=True):
        reset_interview()
        st.rerun()

st.title("🎤 AI Mock Interview Agent")

# ---- screen 1: start
if not s.started:
    st.info("Left sidebar mein API key, role aur resume daalo, phir Start dabao.")
    ready = s.api_key or not PROVIDERS[s.provider]["needs_key"]
    if st.button("▶️ Start interview", type="primary", disabled=not ready):
        with st.spinner("Interviewer pehla question soch raha hai..."):
            s.current_q = generate_question()
        s.started = True
        st.rerun()
    if not ready:
        st.caption("API key daale bina start nahi hoga.")

# ---- screen 2: interview in progress
elif not s.finished:
    done = len(s.results)
    st.progress(done / s.total_q, text=f"Question {done + 1} of {s.total_q}")
    st.subheader(f"Q{done + 1}. {s.current_q}")

    # draft clear (widget banne se PEHLE hona chahiye)
    if s.clear_draft:
        s.draft = ""
        s.clear_draft = False

    # voice input
    audio = st.audio_input("🎙️ Bolke answer do (optional)", key=f"audio_{s.audio_n}")
    if audio is not None:
        data = audio.getvalue()
        digest = hashlib.md5(data).hexdigest()
        if digest != s.last_audio:
            with st.spinner("Transcribe ho raha hai..."):
                try:
                    s.draft = transcribe(data)
                    s.last_audio = digest
                except Exception as e:
                    st.error(f"Voice transcription fail: {e}. Type karke answer do.")

    st.text_area("✍️ Tumhara answer (voice ke baad yahan edit bhi kar sakte ho)", key="draft", height=180)

    if st.button("✅ Submit answer", type="primary"):
        with st.spinner("Answer evaluate ho raha hai..."):
            fb = evaluate_answer(s.current_q, s.draft)
        s.results.append({"question": s.current_q, "answer": s.draft, **fb})
        s.clear_draft = True
        s.audio_n += 1
        s.last_audio = ""
        if len(s.results) >= s.total_q:
            s.finished = True
        else:
            with st.spinner("Next question..."):
                s.current_q = generate_question()
        st.rerun()

    # last answer ka feedback turant dikhao
    if s.results:
        last = s.results[-1]
        with st.expander(f"📝 Pichle answer ka feedback ({last['score']}/10)", expanded=True):
            st.markdown(f"**Achha tha:** {last['strengths']}")
            st.markdown(f"**Miss hua:** {last['missed']}")
            st.markdown(f"**Better answer:** {last['model_answer']}")

# ---- screen 3: final report
else:
    st.header("📊 Final Report")
    scores = [r["score"] for r in s.results]
    c1, c2, c3 = st.columns(3)
    c1.metric("Average score", f"{sum(scores) / len(scores):.1f} / 10")
    c2.metric("Best", f"{max(scores)} / 10")
    c3.metric("Weakest", f"{min(scores)} / 10")

    weak = Counter(r["weak_topic"] for r in s.results if r["score"] < 7)
    st.subheader("🔴 Revise karne wale topics")
    if weak:
        for topic, n in weak.most_common():
            st.write(f"- **{topic}**" + (f" (x{n})" if n > 1 else ""))
    else:
        st.write("Sab answers 7+ the. Shabaash! Level badha ke dobara try karo.")

    if not s.summary:
        with st.spinner("Coach summary ban rahi hai..."):
            s.summary = final_summary()
    st.subheader("🧭 Coach ki salaah")
    st.markdown(s.summary)

    st.subheader("Question-wise detail")
    report_md = [f"# Mock Interview Report: {s.role} ({s.level})\n", s.summary, "\n---\n"]
    for i, r in enumerate(s.results, 1):
        with st.expander(f"Q{i} ({r['score']}/10): {r['question']}"):
            st.markdown(f"**Tumhara answer:** {r['answer'] or '(blank)'}")
            st.markdown(f"**Achha tha:** {r['strengths']}")
            st.markdown(f"**Miss hua:** {r['missed']}")
            st.markdown(f"**Better answer:** {r['model_answer']}")
        report_md.append(f"## Q{i} ({r['score']}/10): {r['question']}\n**Your answer:** {r['answer']}\n\n"
                         f"**Missed:** {r['missed']}\n\n**Model answer:** {r['model_answer']}\n")
    st.download_button("⬇️ Report download (.md)", "\n".join(report_md), file_name="interview_report.md")
