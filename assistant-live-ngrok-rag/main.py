import os
import json
import asyncio
import wave
import io
from threading import Thread

from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket as FastAPIWebSocket
from fastapi.responses import HTMLResponse
from pyngrok import ngrok


load_dotenv()

app = FastAPI()

audio_buffer = bytearray()
buffer_lock = asyncio.Lock()
connected_agents: set[FastAPIWebSocket] = set()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip() or None
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in environment or .env")

from google import genai
from google.genai import types

GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip() or "gemini-2.5-flash"
gemini_client = genai.Client(api_key=GEMINI_API_KEY)


def pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def load_kb_text() -> str:
    parts: list[str] = []
    kb_dir = "kb_docs"
    if not os.path.isdir(kb_dir):
        return ""

    for fname in sorted(os.listdir(kb_dir)):
        fpath = os.path.join(kb_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                parts.append(f"\n---\nSOURCE: {fname}\n---\n{f.read().strip()}\n")
        except Exception:
            continue

    return "\n".join(parts).strip()


KB_TEXT = load_kb_text()

kb_max_chars = int((os.getenv("KB_MAX_CHARS") or "12000").strip() or "12000")
KB_FOR_INSTRUCTION = (KB_TEXT or "")[:kb_max_chars]

audio_meta_lock = asyncio.Lock()
last_sample_rate = 16000
generation_lock = asyncio.Lock()
generation_task: asyncio.Task | None = None


async def maybe_generate_suggestion():
    global generation_task
    if generation_task and not generation_task.done():
        return
    generation_task = asyncio.create_task(generate_suggestion_once())


async def generate_suggestion_once():
    global last_sample_rate
    async with generation_lock:
        async with buffer_lock:
            if not audio_buffer:
                return
            audio_bytes = bytes(audio_buffer)
            audio_buffer.clear()

        async with audio_meta_lock:
            sr = last_sample_rate

        sys_inst = (
            "You are an expert customer support copilot assisting a human agent during a live call. "
            "Your job is to help the agent solve the customer’s problem quickly, correctly, and politely. "
            "Use the knowledge base below as the source of truth. If the KB does not contain the answer, say what is missing and propose safe next steps.\n\n"
            "KNOWLEDGE BASE (read-only):\n"
            f"{KB_FOR_INSTRUCTION}\n\n"
            "OUTPUT RULES:\n"
            "- Write for the AGENT (not for the customer).\n"
            "- Be concise, but include enough detail to execute.\n"
            "- Prefer step-by-step troubleshooting.\n"
            "- If you need info, ask 1-3 targeted clarifying questions.\n"
            "- Do not mention ‘knowledge base’ or internal policy names to the customer.\n\n"
            "Return your response in this exact structure:\n"
            "1) Customer summary: <1-2 lines>\n"
            "2) Likely issue: <1 line>\n"
            "3) Recommended actions (bullets):\n"
            "   - <step 1>\n"
            "   - <step 2>\n"
            "4) What to say next (verbatim): <1-3 sentences the agent can read>\n"
            "5) If customer resists / edge cases: <1-3 bullets>\n"
            "6) Escalate if: <bullets with clear triggers>\n"
            "7) Clarifying questions (if needed): <1-3 questions>\n"
        )

        wav_bytes = pcm16_to_wav_bytes(audio_bytes, sr)
        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

        def _call_gemini():
            return gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=["Listen to the call audio and suggest what the agent should say next.", audio_part],
                config=types.GenerateContentConfig(
                    system_instruction=sys_inst,
                    temperature=0.2,
                    max_output_tokens=256,
                ),
            )

        try:
            resp = await asyncio.to_thread(_call_gemini)
            out = getattr(resp, "text", None)
            if isinstance(out, str) and out.strip():
                await send_to_agents({"type": "ai_suggestion", "text": out.strip()})
        except Exception as e:
            await send_to_agents({"type": "status", "text": f"Gemini generate_content error: {str(e)}"})


@app.post("/omi_audio")
async def omi_audio(request: Request):
    data = await request.body()
    try:
        sr = int(request.query_params.get("sample_rate") or 16000)
    except Exception:
        sr = 16000
    async with audio_meta_lock:
        global last_sample_rate
        last_sample_rate = sr
    async with buffer_lock:
        audio_buffer.extend(data)
    await maybe_generate_suggestion()
    return {"status": "ok"}


@app.post("/")
async def omi_audio_compat_root(request: Request):
    data = await request.body()
    try:
        sr = int(request.query_params.get("sample_rate") or 16000)
    except Exception:
        sr = 16000
    async with audio_meta_lock:
        global last_sample_rate
        last_sample_rate = sr
    async with buffer_lock:
        audio_buffer.extend(data)
    await maybe_generate_suggestion()
    return {"status": "ok"}


@app.websocket("/agent_ws")
async def agent_ws(websocket: FastAPIWebSocket):
    await websocket.accept()
    connected_agents.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except Exception:
        pass
    finally:
        connected_agents.discard(websocket)


async def send_to_agents(msg: dict):
    dead: list[FastAPIWebSocket] = []
    for ws in connected_agents:
        try:
            await ws.send_text(json.dumps(msg))
        except Exception:
            dead.append(ws)
    for ws in dead:
        connected_agents.discard(ws)


def start_gemini_thread():
    return


Thread(target=start_gemini_thread, daemon=True).start()


@app.get("/")
def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


if __name__ == "__main__":
    public_base_url: str | None = None

    ngrok_authtoken = os.getenv("NGROK_AUTHTOKEN")
    if ngrok_authtoken:
        ngrok.set_auth_token(ngrok_authtoken.strip())

    enable_ngrok = (os.getenv("ENABLE_NGROK", "true").strip().lower() != "false")
    if enable_ngrok:
        try:
            http_tunnel = ngrok.connect(8000)
            public_base_url = http_tunnel.public_url
        except Exception as e:
            print("[ngrok] disabled:", str(e))

    if public_base_url:
        print("Ngrok public URL:", public_base_url)
        print("Use this for Omi webhook:", f"{public_base_url}/omi_audio")
    else:
        print("Running without ngrok.")
        print("Local UI:", "http://127.0.0.1:8000/")
        print("Local Omi webhook:", "http://127.0.0.1:8000/omi_audio")
        print("To enable ngrok, set NGROK_AUTHTOKEN in .env (and optionally ENABLE_NGROK=true).")

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
