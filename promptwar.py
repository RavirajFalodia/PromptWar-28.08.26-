import streamlit as st
from openai import OpenAI
import PyPDF2
import re
import time

# ==========================================
# HARDCODED CONFIGURATION
# ==========================================
BASE_URL = "https://api.groq.com/openai/v1"

# Page Setup
st.set_page_config(page_title="Hiring AI Arena", page_icon="🤖", layout="wide")

# Custom CSS for a bit more "design" flair
st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        border-radius: 4px 4px 0px 0px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-size: 18px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🤖 Multi-Agent Candidate Evaluation Arena")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter your API Key (OpenAI / Groq)", type="password")
    
    st.markdown("### 🧠 AI Model Settings")
    # NEW: Option to select recommended models or type a custom one
    selected_option = st.selectbox(
        "Select AI Model", 
        [
            "qwen/qwen3.6-27b (Recommended Main)", 
            "openai/gpt-oss-120b (Backup)", 
            "openai/gpt-oss-20b", 
            "Enter Custom Model..."
        ], 
        index=0
    )
    
    # Logic to show a text box if they want a custom model
    if selected_option == "Enter Custom Model...":
        model_name = st.text_input("Type exact model ID here:", value="llama-3.1-8b-instant")
    else:
        # This strips out the "(Recommended)" text so the API just gets the pure model ID
        model_name = selected_option.split(" ")[0] 
        
    st.markdown("---")
    st.markdown("**Pipeline Steps:**\n1. Overview & Table\n2. 4 Independent Evaluations\n3. Boardroom Debate\n4. Final Arbiter Report")

# Helper function to query the LLM
def query_llm(client, system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3 
    )
    return response.choices[0].message.content

# Helper function to extract text
def extract_text(uploaded_file):
    if uploaded_file.name.endswith('.pdf'):
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    else:
        return uploaded_file.getvalue().decode("utf-8")

def clean_for_speech(text):
    cleaned = re.sub(r'[*_#`]', '', text)
    cleaned = re.sub(r'\[.*?\]', '', cleaned)
    cleaned = re.sub(r'\(.*?\)', '', cleaned)
    cleaned = cleaned.replace('"', '').replace("'", "\\'")
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

# ==========================================
# INPUT SECTION
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📄 Candidate Resume")
    resume_file = st.file_uploader("Upload Resume (.pdf, .txt)", type=["pdf", "txt"], key="res_up")
    resume_paste = st.text_area("Or Paste Resume Text Here", height=150)
    
    resume_text = ""
    if resume_file:
        resume_text = extract_text(resume_file)
    elif resume_paste:
        resume_text = resume_paste

with col2:
    st.markdown("### 🎙️ Interview Transcript")
    transcript_file = st.file_uploader("Upload Transcript (.pdf, .txt)", type=["pdf", "txt"], key="trans_up")
    transcript_paste = st.text_area("Or Paste Transcript Text Here", height=150)
    
    transcript_text = ""
    if transcript_file:
        transcript_text = extract_text(transcript_file)
    elif transcript_paste:
        transcript_text = transcript_paste

st.markdown("---")

# ==========================================
# MULTI-AGENT EXECUTION PIPELINE
# ==========================================
if st.button("🚀 Run Multi-Agent System", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your API key in the sidebar.")
    elif not resume_text or not transcript_text:
        st.error("Please provide both the Resume and the Transcript.")
    else:
        client = OpenAI(api_key=api_key, base_url=BASE_URL)
        combined_input = f"--- RESUME ---\n{resume_text}\n\n--- TRANSCRIPT ---\n{transcript_text}"

        # --- GENERATION PHASE ---
        with st.status("⚙️ Running AI Pipeline (Please wait, processing sequentially)...", expanded=True) as status:
            
            st.write("🔍 Extracting Candidate Facts...")
            profile_system = "Extract strict baseline facts, timelines, and verbatim quotes. Do not evaluate."
            try:
                candidate_profile = query_llm(client, profile_system, f"SOURCE TEXT:\n{combined_input}")
            except Exception as e:
                st.error(f"Error connecting to model '{model_name}'. Try selecting a different model from the sidebar! Details: {e}")
                st.stop()

            st.write("📊 Building Qualifications Table...")
            table_system = "Analyze the resume and transcript. Output ONLY a clean Markdown table with two columns: 'Category' (e.g., Education, Core Skills, Years of Experience, Top Achievement, Weaknesses) and 'Details'. Do not write any intro or outro text."
            qualifications_table = query_llm(client, table_system, combined_input)

            st.write("🧠 4 Agents evaluating (with rate-limit pauses)...")
            personas = {
                "Technical Agent": "You are the Principal Systems Architect. Evaluate technical depth with exact quotes. Use clean bullet points. Give Stance and Confidence.",
                "HR Agent": "You are the Head of People. Assess communication and integrity with exact quotes. Use clean bullet points. Give Stance and Confidence.",
                "Hiring Manager Agent": "You are the Engineering Director. Evaluate business impact with exact quotes. Use clean bullet points. Give Stance and Confidence.",
                "Skeptic Agent": "You are the Risk Auditor. Critically analyze for red flags. Use clean bullet points. Give Stance and Confidence."
            }
            
            evaluations = {}
            for name, prompt in personas.items():
                st.write(f"   ↳ {name} is thinking...")
                try:
                    result = query_llm(client, prompt, f"Profile:\n{candidate_profile}\n\n{combined_input}")
                    evaluations[name] = result if result else "API Error."
                except Exception as e:
                    evaluations[name] = f"Error: {e}"
                time.sleep(3) # Pauses between agents to prevent rate limit blocks

            st.write("💬 Simulating Boardroom Debate...")
            debate_system = "Simulate a spoken boardroom debate among the 4 agents. No markdown asterisks. Format as 'Agent Name: dialogue'."
            debate_transcript = query_llm(client, debate_system, str(evaluations))

            st.write("🏆 Writing Final Decision...")
            arbiter_system = "You are the Executive Decision Arbiter. Give Final Recommendation [HIRE/NO HIRE], Confidence, Rationale, Strengths, and Concerns. Use formatting."
            final_report = query_llm(client, arbiter_system, f"Evals:\n{evaluations}\n\nDebate:\n{debate_transcript}")
            
            status.update(label="✅ Pipeline Complete!", state="complete", expanded=False)

        # ==========================================
        # DISPLAY PHASE (Designed with Tabs)
        # ==========================================
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Quick Overview", "🧠 Agent Evaluations", "💬 Boardroom Debate", "🏆 Final Decision"])

        with tab1:
            st.subheader("Candidate Qualifications Overview")
            st.markdown(qualifications_table)
            with st.expander("View Raw Extracted Facts & Quotes"):
                st.info(candidate_profile)

        with tab2:
            st.subheader("Independent Agent Conclusions")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### 🛠️ Technical Agent")
                st.info(evaluations["Technical Agent"])
                st.markdown("### 🤝 HR Agent")
                st.info(evaluations["HR Agent"])
            with col_b:
                st.markdown("### 📈 Hiring Manager")
                st.info(evaluations["Hiring Manager Agent"])
                st.markdown("### 🕵️ Skeptic Agent")
                st.warning(evaluations["Skeptic Agent"])

        with tab3:
            st.subheader("Live Audio Debate")
            
            clean_speech_text = clean_for_speech(debate_transcript)
            tts_html = f"""
            <div style="background-color: #1e1e24; padding: 16px; border-radius: 10px; border: 1px solid #333; margin-bottom: 20px;">
                <div style="display: flex; align-items: center; gap: 15px; flex-wrap: wrap;">
                    <button onclick="playDebate()" style="background-color: #2e6fdf; color: white; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 15px;">
                        ▶️ Play Voice Debate
                    </button>
                    <button onclick="stopDebate()" style="background-color: #444; color: white; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 15px;">
                        ⏹️ Stop
                    </button>
                    <div style="display: flex; align-items: center; gap: 8px; color: #eee; font-size: 14px; margin-left: auto;">
                        <label for="speedSelect"><b>Speed:</b></label>
                        <select id="speedSelect" style="padding: 6px 12px; border-radius: 6px; background-color: #2b2b36; color: white; border: 1px solid #555;">
                            <option value="1.05" selected>1.05x (Natural)</option>
                            <option value="1.2">1.2x (Fast)</option>
                        </select>
                    </div>
                </div>
                <div id="speakerStatus" style="margin-top: 12px; font-size: 13px; color: #00d26a; font-family: monospace;"></div>
            </div>

            <script>
            let isPlaying = false;
            let availableVoices = [];
            window.speechSynthesis.onvoiceschanged = () => {{ availableVoices = window.speechSynthesis.getVoices(); }};
            availableVoices = window.speechSynthesis.getVoices();

            function stopDebate() {{
                isPlaying = false;
                window.speechSynthesis.cancel();
                document.getElementById('speakerStatus').innerText = "⏹️ Playback stopped.";
            }}

            function playDebate() {{
                window.speechSynthesis.cancel();
                isPlaying = true;
                
                const rawText = `{clean_speech_text}`;
                const lines = rawText.split(/(?=(?:Technical Agent|HR Agent|Hiring Manager Agent|Skeptic Agent):)/i).filter(l => l.trim().length > 0);
                const speed = parseFloat(document.getElementById('speedSelect').value) || 1.05;
                let currentIdx = 0;

                function getAllVoicesByGender(gender) {{
                    if (gender === 'female') {{
                        let fVoices = availableVoices.filter(v => v.name.includes('Female') || v.name.includes('Zira') || v.name.includes('Samantha'));
                        return fVoices.length > 0 ? fVoices : availableVoices;
                    }} else {{
                        let mVoices = availableVoices.filter(v => v.name.includes('Male') || v.name.includes('David') || v.name.includes('Daniel') || v.name.includes('Mark'));
                        return mVoices.length > 0 ? mVoices : availableVoices;
                    }}
                }}

                function speakLine() {{
                    if (!isPlaying || currentIdx >= lines.length) {{
                        isPlaying = false;
                        document.getElementById('speakerStatus').innerText = "✅ Debate playback finished.";
                        return;
                    }}

                    const line = lines[currentIdx].trim();
                    const utterance = new SpeechSynthesisUtterance(line);
                    utterance.rate = speed;
                    const maleVoices = getAllVoicesByGender('male');
                    const femaleVoices = getAllVoicesByGender('female');

                    if (/Technical Agent/i.test(line)) {{
                        utterance.pitch = 0.8; utterance.voice = maleVoices[0];
                        document.getElementById('speakerStatus').innerText = "🗣️ Speaking: Technical Agent";
                    }} 
                    else if (/HR Agent/i.test(line)) {{
                        utterance.pitch = 1.3; utterance.voice = femaleVoices[0];
                        document.getElementById('speakerStatus').innerText = "🗣️ Speaking: HR Agent";
                    }} 
                    else if (/Skeptic Agent/i.test(line)) {{
                        utterance.pitch = 1.4; utterance.voice = maleVoices.length > 1 ? maleVoices[maleVoices.length - 1] : maleVoices[0];
                        document.getElementById('speakerStatus').innerText = "🗣️ Speaking: Skeptic Agent";
                    }} 
                    else if (/Hiring Manager/i.test(line)) {{
                        utterance.pitch = 0.9; utterance.voice = femaleVoices.length > 1 ? femaleVoices[1] : femaleVoices[0];
                        document.getElementById('speakerStatus').innerText = "🗣️ Speaking: Hiring Manager Agent";
                    }} 
                    else {{ utterance.pitch = 1.0; }}

                    utterance.onend = () => {{ currentIdx++; speakLine(); }};
                    utterance.onerror = () => {{ currentIdx++; speakLine(); }};
                    window.speechSynthesis.speak(utterance);
                }}
                speakLine();
            }}
            </script>
            """
            st.components.v1.html(tts_html, height=130)
            
            st.markdown(debate_transcript)

        with tab4:
            st.subheader("Executive Decision Report")
            st.success("Analysis Complete")
            st.markdown(final_report)

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.caption(f"⚙️ Running on **{model_name}** via **{BASE_URL}**")