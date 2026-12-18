# AI Mock Interview Agent (100% free)

Resume upload + role select + voice/text answers + feedback + final report.

## Option A: Laptop pe chalao (double-click)

- Windows: `run.bat` double-click. Mac/Linux: `./run.sh`
- Sidebar mein **Groq** select karo, free key paste karo (console.groq.com), Start dabao.

## Option B: Free website bana ke deploy karo (Streamlit Community Cloud)

1. github.com pe free account banao, **New repository** banao (Private bhi chalega).
2. Is folder ki files upload karo: `app.py`, `requirements.txt`, `README.md`
   (`run.bat`, `run.sh`, `venv` folder upload mat karo).
3. share.streamlit.io pe GitHub se login karo, **Create app** dabao.
4. Repository choose karo, Main file path: `app.py`, phir **Deploy**.
5. 2-5 minute mein tumhara link milega, jaise `https://tumhara-naam.streamlit.app`.

### Deploy ke baad dhyan rakho
- Cloud pe **Groq** provider use karo. Ollama sirf laptop pe chalta hai.
- Voice cloud pe Groq ke free Whisper se chalta hai, mic ke liye browser permission Allow karo.
- API key sidebar mein har baar paste karo. Key kabhi GitHub pe mat daalo.
- App ka link doosron ko do to wo apni free Groq key se use karein.
- Resume ka text Groq ko bheja jata hai (AI ke liye). Phone number/address jaisi sensitive details hata ke upload karna behtar hai.

## Free limits
Groq/Gemini ki daily limits hoti hain. "Rate limit" error aaye to thodi der baad try karo.
