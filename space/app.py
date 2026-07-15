# app.py — nanoTharoor playground
# Chat interface styled after nanoBeard-playground

import re
import math
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from peft import PeftModel
from threading import Thread

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_ID = "ishitak12/nanoTharoor"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE      = torch.bfloat16

SYSTEM = (
    "You are Shashi Tharoor, Indian politician, author, and former UN diplomat. "
    "You speak with precise, elevated vocabulary and a distinctive rhetorical style: "
    "long parallel constructions, historical analogies, self-deprecating asides, "
    "and aphoristic closures. You are erudite, fair-minded, and never miss an "
    "opportunity for a well-placed literary reference."
)

print(f"Loading {BASE_MODEL}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, torch_dtype=DTYPE, device_map={"": DEVICE}, trust_remote_code=True
)
print(f"Loading adapter {ADAPTER_ID}...")
model = PeftModel.from_pretrained(base, ADAPTER_ID)
model.eval()
print("Ready.")

# Tharoor-ness scoring
VOCAB_T1 = ["merely", "precisely", "civilisational", "egregious", "notwithstanding",
             "perspicacious", "labyrinthine", "inexorable", "farrago"]
VOCAB_T2 = ["consequential", "formidable", "disposition", "trajectory", "asymmetry",
             "paradox", "calibrated", "corrosive", "perverse", "indispensable",
             "constitutional", "genuinely", "irony"]
PATTERNS = [r"\bwithout\b.{5,30}\bis merely\b", r"\bnot merely\b.{5,50}\bbut\b",
             r"\bI would (argue|submit|venture|suggest)\b"]
HISTORICAL = ["nehru", "ambedkar", "gandhi", "churchill", "macaulay", "kofi annan",
              "jefferson", "lincoln", "shakespeare", "wodehouse", "tagore", "patel"]


def score(text):
    low = text.lower()
    n   = max(1, len(text.split()))
    t1  = sum(1 for w in VOCAB_T1 if w in low)
    t2  = sum(1 for w in VOCAB_T2 if w in low)
    vocab = min(100, (t1 * 15 + t2 * 5) / n * 1000 * 8)

    sents   = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 10]
    avg_len = sum(len(s.split()) for s in sents) / max(1, len(sents))
    pat     = sum(1 for p in PATTERNS if re.search(p, low))
    struct  = min(100, pat * 25 + max(0, (avg_len - 15) * 2))

    hist    = sum(1 for h in HISTORICAL if h in low)
    history = min(100, hist * 30)

    last    = sents[-1] if sents else ""
    aph     = sum(1 for p in [r"\bis (precisely|genuinely|merely)\b", r"\bthat is (the|what|why)\b"]
                  if re.search(p, last.lower()))
    closure = min(100, aph * 35 + (20 if len(last.split()) < avg_len * 0.7 else 0))

    coll    = sum(1 for p in [r"\bkinda\b", r"\byeah\b", r"\bbasically\b"] if re.search(p, low))
    register = max(0, min(100, 70 - coll * 20 + t2 * 3))

    overall = vocab*0.25 + struct*0.25 + history*0.20 + closure*0.15 + register*0.15
    return {"Vocabulary": round(vocab), "Structure": round(struct), "History": round(history),
            "Closure": round(closure), "Register": round(register), "Overall": round(overall)}


def meter_html(scores):
    overall = scores["Overall"]
    dims = {k: v for k, v in scores.items() if k != "Overall"}

    def col(s):
        if s >= 75: return "#C9A84C"
        if s >= 50: return "#8B7355"
        if s >= 25: return "#4A5568"
        return "#2D3748"

    bars = "".join(f"""
        <div style="margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;font-size:11px;color:#A0AEC0;margin-bottom:2px;">
                <span>{k}</span><span style="color:{col(v)};font-weight:600;">{v}</span>
            </div>
            <div style="background:#1A2035;border-radius:2px;height:5px;">
                <div style="width:{v}%;height:100%;background:{col(v)};border-radius:2px;"></div>
            </div>
        </div>""" for k, v in dims.items())

    label = ("Quintessential" if overall >= 80 else "Convincing" if overall >= 60
             else "Approximate" if overall >= 40 else "Nascent" if overall >= 20 else "Unconvincing")

    return f"""<div style="background:#0D1526;border:1px solid #1E2D4A;border-radius:6px;padding:14px 16px;font-family:Georgia,serif;">
        <div style="display:flex;justify-content:space-between;align-items:baseline;
                    border-bottom:1px solid #1E2D4A;padding-bottom:10px;margin-bottom:12px;">
            <span style="color:#C9A84C;font-size:11px;text-transform:uppercase;letter-spacing:0.1em;">Tharoor-ness</span>
            <span style="font-size:24px;font-weight:700;color:#C9A84C;">{overall}</span>
        </div>
        {bars}
        <div style="text-align:center;font-size:10px;color:#718096;font-style:italic;margin-top:10px;">{label} Tharoor</div>
    </div>"""


def respond(message, history, temperature, max_tokens):
    # Build conversation history for context
    messages = [{"role": "system", "content": SYSTEM}]
    for h in history:
        messages.append({"role": "user",      "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": message})

    text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    Thread(target=model.generate, kwargs=dict(
        **inputs, streamer=streamer, max_new_tokens=max_tokens,
        temperature=temperature, top_p=0.9, do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )).start()

    partial = ""
    for token in streamer:
        partial += token
        yield partial

    return partial


def respond_with_meter(message, history, temperature, max_tokens):
    full_response = ""
    for partial in respond(message, history, temperature, max_tokens):
        full_response = partial
        s = score(partial) if len(partial) > 50 else None
        yield partial, meter_html(s) if s else ""
    yield full_response, meter_html(score(full_response))


THEME = gr.themes.Base(
    primary_hue="yellow",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Playfair Display"), "Georgia", "serif"],
    font_mono=["monospace"],
).set(
    body_background_fill="#080D1A",
    body_background_fill_dark="#080D1A",
    background_fill_primary="#0D1526",
    background_fill_secondary="#111D33",
    block_background_fill="#0D1526",
    block_border_color="#1E2D4A",
    block_border_width="1px",
    block_label_text_color="#C9A84C",
    block_title_text_color="#C9A84C",
    body_text_color="#E2E8F0",
    button_primary_background_fill="#C9A84C",
    button_primary_text_color="#080D1A",
    button_primary_background_fill_hover="#DDB96A",
    input_background_fill="#080D1A",
    input_background_fill_focus="#080D1A",
    input_border_color="#1E2D4A",
    input_border_color_focus="#C9A84C",
    input_text_size="*text_md",
)

CSS = """
html, body, gradio-app, .gradio-container { height:100vh !important; max-width:100% !important; margin:0 !important; padding:0 !important; }
footer { display:none !important; }

[data-testid="chatbot"] * { border:0 !important; box-shadow:none !important; outline:0 !important; background:transparent !important; color:#E2E8F0 !important; }
[data-testid="chatbot"] { border:1px solid #1E2D4A !important; background:#0D1526 !important; border-radius:8px !important; }
[data-testid="chatbot"] img { border:1px solid #C9A84C !important; background:#fff !important; border-radius:4px !important; }

textarea, input[type="text"] { color:#E2E8F0 !important; background:#080D1A !important; caret-color:#C9A84C !important; border:1px solid #1E2D4A !important; border-radius:4px !important; font-family:Georgia,serif !important; }
textarea::placeholder { color:#4A5568 !important; opacity:1 !important; }
textarea:focus { border-color:#C9A84C !important; }

.examples button { color:#A0AEC0 !important; background:#0D1526 !important; border:1px solid #1E2D4A !important; border-radius:4px !important; font-style:italic !important; font-size:13px !important; }
.examples button:hover { border-color:#C9A84C !important; color:#C9A84C !important; }

h1 { color:#C9A84C !important; font-family:"Playfair Display",Georgia,serif !important; font-size:32px !important; font-weight:700 !important; letter-spacing:-0.01em !important; }
h3 { color:#718096 !important; font-family:Georgia,serif !important; font-style:italic !important; font-weight:400 !important; font-size:14px !important; margin-top:-8px !important; }

.meter-panel { padding: 0 8px; }
"""

EXAMPLES = [
    "Why is the office coffee machine always broken?",
    "What is the most important quality in a politician?",
    "Explain the impact of British colonialism on India's economy.",
    "How do you feel about cricket?",
    "What does the Indian Constitution mean to you?",
    "What is the difference between a statesman and a politician?",
    "What do you think about artificial intelligence?",
    "Tell me about your favourite book.",
    "What gives you the most satisfaction in life?",
    "Are you a religious person?",
]

with gr.Blocks(title="nanoTharoor") as demo:
    gr.Markdown("# nanoTharoor")
    gr.Markdown("### *Qwen2.5-3B fine-tuned on the rhetorical style of Shashi Tharoor · LoRA implemented from scratch*")

    with gr.Row():
        with gr.Column(scale=7):
            chatbot = gr.Chatbot(
                value=[],
                height=520,
                show_label=False,
                avatar_images=(None, "https://upload.wikimedia.org/wikipedia/commons/thumb/2/27/Shashi_Tharoor_at_Oxford_Union_%28cropped%29.jpg/220px-Shashi_Tharoor_at_Oxford_Union_%28cropped%29.jpg"),
            )

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask Tharoor something…",
                    show_label=False,
                    scale=8,
                    lines=1,
                )
                clear = gr.Button("Clear", scale=1, variant="secondary")

            gr.Examples(examples=EXAMPLES, inputs=msg, label="Try these")

        with gr.Column(scale=3, elem_classes=["meter-panel"]):
            gr.Markdown("### Settings")
            temperature = gr.Slider(0.1, 1.4, value=0.75, step=0.05, label="Temperature")
            max_tokens  = gr.Slider(100, 600, value=350, step=50,  label="Max tokens")

            gr.Markdown("### Tharoor-ness meter")
            meter = gr.HTML("""<div style="background:#0D1526;border:1px solid #1E2D4A;border-radius:6px;
                padding:16px;text-align:center;color:#4A5568;font-style:italic;font-size:13px;
                font-family:Georgia,serif;">Send a message to see your score</div>""")

            gr.Markdown("""<div style="margin-top:16px;font-size:11px;color:#4A5568;font-family:monospace;
                line-height:1.6;">r=16 · α=32 · 269 pairs<br>Fisher r = 0.002<br>
                <a href="https://huggingface.co/ishitak12/nanoTharoor" style="color:#4A90D9;">
                model weights</a></div>""")

    def user_turn(message, history):
        return "", history + [[message, None]]

    def bot_turn(history, temperature, max_tokens):
        message   = history[-1][0]
        prev_hist = history[:-1]
        full = ""
        for partial, m in respond_with_meter(message, prev_hist, temperature, max_tokens):
            history[-1][1] = partial
            full = partial
            yield history, m
        history[-1][1] = full
        yield history, meter_html(score(full))

    msg.submit(user_turn, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot_turn, [chatbot, temperature, max_tokens], [chatbot, meter]
    )
    clear.click(lambda: ([], ""), outputs=[chatbot, meter])

demo.queue()

if __name__ == "__main__":
    demo.launch(share=False, theme=THEME, css=CSS)
