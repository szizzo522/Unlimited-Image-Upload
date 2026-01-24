"""
Vision Solver GUI (Drag & Drop) — STRICT OUTPUT
- Claude Vision extracts: question_number, question_text, choices (if any)
- DeepSeek R1 solves continuously (same conversation)
- GUI prints ONLY: number + question + answer letter (if any) + answer text

Quality-of-life:
- Clear button clears BOTH file list + output box (leaves only "🧹 Cleared.")
- Answer letter is BOLD
- Zoom font size: Ctrl + MouseWheel, Ctrl+Plus, Ctrl+Minus, Ctrl+0
"""

import os
import re
import json
import time
import base64
import queue
import threading
from dataclasses import dataclass
from typing import List, Optional, Dict

import requests
from PIL import Image

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from tkinterdnd2 import DND_FILES, TkinterDnD


# ----------------------------
# Configuration
# ----------------------------
# Option A (recommended): set in Windows env var OPENROUTER_API_KEY
# Option B (hard-code): paste key below
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
# OPENROUTER_API_KEY = "sk-or-PASTE_YOUR_KEY_HERE"

VISION_MODEL = "anthropic/claude-3.5-sonnet"
REASONING_MODEL = "deepseek/deepseek-r1"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

APP_TITLE = "Vision Solver GUI (Strict)"
HTTP_REFERER = "http://localhost"
X_TITLE = "VisionSolverGUI-Strict"


# ----------------------------
# Helpers
# ----------------------------
def is_image_file(path: str) -> bool:
    ext = os.path.splitext(path.lower())[1]
    return ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"]


def normalize_dnd_paths(dnd_data: str) -> List[str]:
    """
    TkDND returns paths like:
      {C:/path with spaces/file.png} C:/other.png
    """
    results = []
    token = ""
    in_braces = False

    for ch in dnd_data:
        if ch == "{":
            in_braces = True
            token = ""
        elif ch == "}":
            in_braces = False
            if token.strip():
                results.append(token.strip())
            token = ""
        elif ch.isspace() and not in_braces:
            if token.strip():
                results.append(token.strip())
            token = ""
        else:
            token += ch

    if token.strip():
        results.append(token.strip())

    return [p.replace("/", os.sep) for p in results]


def image_to_data_url(path: str) -> str:
    with Image.open(path) as im:
        fmt = (im.format or "PNG").upper()

    mime = {
        "PNG": "image/png",
        "JPG": "image/jpeg",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
        "TIF": "image/tiff",
    }.get(fmt, "image/png")

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


def first_json_object(text: str):
    """
    Extract first JSON object OR array from model output.
    Supports:
      - {...}
      - [...]
    Even if wrapped in extra text.
    """
    text = text.strip()

    if text.startswith("{") or text.startswith("["):
        try:
            return json.loads(text)
        except Exception:
            pass

    # Try array
    m = re.search(r"\[\s*\{.*?\}\s*(?:,\s*\{.*?\}\s*)*\]", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))

    # Then object
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))

    return json.loads(text)


def divider(title: str = "", width: int = 70) -> str:
    if not title:
        return "-" * width + "\n"
    t = f" {title} "
    left = max(0, (width - len(t)) // 2)
    right = max(0, width - len(t) - left)
    return ("-" * left) + t + ("-" * right) + "\n"


def compact_path(p: str, keep: int = 70) -> str:
    if len(p) <= keep:
        return p
    return "..." + p[-(keep - 3):]


def normalize_choice_key(k: str) -> str:
    k = k.strip().upper()
    if len(k) == 1 and k.isalpha():
        return k
    k = re.sub(r"[^A-Z]", "", k)  # remove punctuation
    return k[:1] if k else ""


@dataclass
class QuestionItem:
    number: str
    question: str
    choices: Dict[str, str]
    image_path: str


class OpenRouterClient:
    def __init__(self, api_key: str, timeout: int = 90):
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": HTTP_REFERER,
            "X-Title": X_TITLE,
        }

    def chat(self, model: str, messages: list, max_retries: int = 3) -> str:
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    OPENROUTER_URL,
                    headers=self._headers(),
                    data=json.dumps({"model": model, "messages": messages}),
                    timeout=self.timeout,
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:3000]}")
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
                else:
                    raise last_err


# ----------------------------
# Vision extraction (accepts multiple formats)
# ----------------------------
def extract_questions_with_vision(client: OpenRouterClient, image_path: str) -> List[QuestionItem]:
    """
    Claude Vision may return:
      A) {"items":[{number, question, choices}, ...]}
      B) [{number, question, choices}, ...]
      C) {"questions":["...","..."]} (fallback)

    Normalize into List[QuestionItem].
    """
    data_url = image_to_data_url(image_path)

    system = (
        "You are an OCR + test-question extractor.\n"
        "Extract ALL questions visible in the image.\n\n"
        "Return ONLY valid JSON.\n"
        "Preferred shape:\n"
        "{\n"
        "  \"items\": [\n"
        "    {\n"
        "      \"number\": \"<question number if present else empty>\",\n"
        "      \"question\": \"<question text>\",\n"
        "      \"choices\": {\"A\":\"...\",\"B\":\"...\"}\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- If choices aren't present, use \"choices\": {}\n"
        "- Preserve math symbols and units.\n"
        "- Do NOT solve.\n"
        "- If no questions, return {\"items\": []}\n"
        "- Output ONLY JSON.\n"
    )

    user_content = [
        {"type": "text", "text": "Extract questions and choices if present. Output ONLY JSON."},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]

    content = client.chat(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )

    obj = first_json_object(content)

    items = None
    if isinstance(obj, dict) and isinstance(obj.get("items", None), list):       # Case A
        items = obj["items"]
    elif isinstance(obj, list):                                                  # Case B
        items = obj
    elif isinstance(obj, dict) and isinstance(obj.get("questions", None), list): # Case C
        items = [{"number": "", "question": q, "choices": {}} for q in obj["questions"]]
    else:
        return []

    out: List[QuestionItem] = []
    for it in items:
        if not isinstance(it, dict):
            continue

        num = str(it.get("number", "")).strip()
        q = str(it.get("question", "")).strip()

        choices_raw = it.get("choices", {})
        choices: Dict[str, str] = {}
        if isinstance(choices_raw, dict):
            for k, v in choices_raw.items():
                kk = normalize_choice_key(str(k))
                vv = str(v).strip()
                if kk and vv:
                    choices[kk] = vv

        if q:
            out.append(QuestionItem(number=num, question=q, choices=choices, image_path=image_path))

    return out


# ----------------------------
# Continuous DeepSeek R1 solving (STRICT JSON output)
# ----------------------------
class ContinuousR1Solver:
    """
    One continuous conversation with R1.
    R1 MUST output ONLY JSON:
      {
        "number": "...",
        "question": "...",
        "answer_letter": "A/B/C/D" or "",
        "answer_text": "..."
      }
    """
    def __init__(self, client: OpenRouterClient):
        self.client = client
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are a test-solver.\n"
                    "You MUST output ONLY valid JSON and nothing else.\n"
                    "No explanations, no markdown, no extra keys.\n\n"
                    "Output format exactly:\n"
                    "{\n"
                    "  \"number\": \"...\",\n"
                    "  \"question\": \"...\",\n"
                    "  \"answer_letter\": \"A\" or \"\" ,\n"
                    "  \"answer_text\": \"...\"\n"
                    "}\n\n"
                    "Rules:\n"
                    "- If multiple-choice options are provided, choose the best option and set answer_letter.\n"
                    "- If not multiple-choice, answer_letter must be empty string.\n"
                    "- Keep answer_text short and direct.\n"
                ),
            }
        ]

    def solve_one(self, item: QuestionItem) -> Dict[str, str]:
        choices_block = ""
        if item.choices:
            letters = sorted(item.choices.keys())
            lines = [f"{L}) {item.choices[L]}" for L in letters]
            choices_block = "\nChoices:\n" + "\n".join(lines)

        user_prompt = (
            f"Number: {item.number}\n"
            f"Question: {item.question}\n"
            f"{choices_block}\n\n"
            "Return ONLY the required JSON."
        )

        self.messages.append({"role": "user", "content": user_prompt})

        content = self.client.chat(
            model=REASONING_MODEL,
            messages=self.messages,
            max_retries=3
        )

        obj = first_json_object(content)

        # Store assistant response back into conversation
        self.messages.append({"role": "assistant", "content": json.dumps(obj)})

        number = str(obj.get("number", item.number)).strip()
        question = str(obj.get("question", item.question)).strip()
        answer_letter = str(obj.get("answer_letter", "")).strip().upper()
        answer_text = str(obj.get("answer_text", "")).strip()

        if not item.choices:
            answer_letter = ""
        if answer_letter and answer_letter not in ["A", "B", "C", "D", "E", "F"]:
            answer_letter = ""

        return {
            "number": number,
            "question": question,
            "answer_letter": answer_letter,
            "answer_text": answer_text,
        }


# ----------------------------
# GUI App
# ----------------------------
class VisionSolverApp(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("980x720")

        self.client: Optional[OpenRouterClient] = None
        self.files: List[str] = []
        self.worker_thread: Optional[threading.Thread] = None
        self.stop_flag = threading.Event()
        self.ui_queue: "queue.Queue[tuple]" = queue.Queue()

        self._build_ui()
        self._poll_ui_queue()

        if not OPENROUTER_API_KEY:
            self._append_output(
                "⚠️ OPENROUTER_API_KEY is not set.\n"
                "Fix:\n"
                "  setx OPENROUTER_API_KEY \"YOUR_KEY\"\n"
                "Close this app and re-open.\n"
                "OR hard-code it in the script.\n\n"
            )
        else:
            self.client = OpenRouterClient(OPENROUTER_API_KEY)

    def _build_ui(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=12, pady=10)

        self.count_var = tk.StringVar(value="Images uploaded: 0")
        ttk.Label(top, textvariable=self.count_var, font=("Segoe UI", 11, "bold")).pack(side="left")

        ttk.Button(top, text="Add Images (File Picker)", command=self._pick_files).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="Clear", command=self._clear_files).pack(side="right", padx=(6, 0))

        mid = ttk.Frame(self)
        mid.pack(fill="x", padx=12)

        self.drop_zone = ttk.Label(
            mid,
            text="Drag & drop images here\n(PNG/JPG/WebP/BMP/TIFF)\n\nStrict output: #, Question, Answer (letter+text).",
            anchor="center",
            relief="ridge",
            padding=18
        )
        self.drop_zone.pack(fill="x", pady=(0, 10))
        self.drop_zone.drop_target_register(DND_FILES)
        self.drop_zone.dnd_bind("<<Drop>>", self._on_drop)

        controls = ttk.Frame(mid)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Button(controls, text="Start Solving", command=self._start).pack(side="left")
        ttk.Button(controls, text="Stop", command=self._stop).pack(side="left", padx=(8, 0))

        self.status_var = tk.StringVar(value="Status: Idle")
        ttk.Label(controls, textvariable=self.status_var).pack(side="right")

        # Output (zoomable + bold answer letter)
        self.font_family = "Consolas"
        self.font_size = 10
        self.output = ScrolledText(self, wrap="word", font=(self.font_family, self.font_size))
        self.output.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        # Bold tag
        self.output.tag_configure("bold", font=(self.font_family, self.font_size, "bold"))

        # Zoom bindings
        self.bind("<Control-plus>", self._zoom_in)
        self.bind("<Control-equal>", self._zoom_in)   # Ctrl + =
        self.bind("<Control-minus>", self._zoom_out)
        self.bind("<Control-0>", self._zoom_reset)
        self.output.bind("<Control-MouseWheel>", self._on_ctrl_mousewheel)  # Windows

    def _append_output(self, text: str):
        self.output.insert("end", text)
        self.output.see("end")

    def _append_bold(self, text: str):
        self.output.insert("end", text, ("bold",))
        self.output.see("end")

    def _set_status(self, text: str):
        self.status_var.set(f"Status: {text}")

    def _update_count(self):
        self.count_var.set(f"Images uploaded: {len(self.files)}")

    # ---- Zoom helpers ----
    def _set_font_size(self, new_size: int):
        new_size = max(6, min(28, new_size))  # clamp
        self.font_size = new_size
        self.output.configure(font=(self.font_family, self.font_size))
        self.output.tag_configure("bold", font=(self.font_family, self.font_size, "bold"))

    def _zoom_in(self, event=None):
        self._set_font_size(self.font_size + 1)

    def _zoom_out(self, event=None):
        self._set_font_size(self.font_size - 1)

    def _zoom_reset(self, event=None):
        self._set_font_size(10)

    def _on_ctrl_mousewheel(self, event):
        if event.delta > 0:
            self._zoom_in()
        else:
            self._zoom_out()
        return "break"

    # ---- File handling ----
    def _pick_files(self):
        paths = filedialog.askopenfilenames(
            title="Select screenshot images",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        self._add_files(list(paths))

    def _on_drop(self, event):
        paths = normalize_dnd_paths(event.data)
        self._add_files(paths)

    def _add_files(self, paths: List[str]):
        added = 0
        for p in paths:
            if os.path.isdir(p):
                for root, _, files in os.walk(p):
                    for name in files:
                        fp = os.path.join(root, name)
                        if is_image_file(fp) and fp not in self.files:
                            self.files.append(fp)
                            added += 1
            else:
                if is_image_file(p) and p not in self.files:
                    self.files.append(p)
                    added += 1

        self.files.sort(key=lambda x: os.path.basename(x).lower())
        self._update_count()
        self._append_output(f"✅ Added {added} image(s).\n" if added else "ℹ️ No new image files were added.\n")

    def _clear_files(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning("Busy", "Stop the solver before clearing.")
            return

        # Clear files
        self.files.clear()
        self._update_count()

        # Clear output box and leave one line
        self.output.delete("1.0", "end")
        self.output.insert("end", "🧹 Cleared.\n")
        self.output.see("end")

        self._set_status("Idle")

    # ---- Worker controls ----
    def _start(self):
        if not self.client:
            messagebox.showerror("Missing API Key", "OPENROUTER_API_KEY is not set.")
            return
        if not self.files:
            messagebox.showinfo("No images", "Drag & drop images or add them with the file picker.")
            return
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("Already running", "Solver is already running.")
            return

        self.stop_flag.clear()
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        self._set_status("Running")

    def _stop(self):
        self.stop_flag.set()
        self._append_output("\n🛑 Stop requested. Finishing current step...\n")
        self._set_status("Stopping...")

    # ---- UI queue ----
    def _poll_ui_queue(self):
        try:
            while True:
                fn, args = self.ui_queue.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.after(100, self._poll_ui_queue)

    def _ui(self, fn, *args):
        self.ui_queue.put((fn, args))

    # ---- Worker pipeline ----
    def _worker(self):
        assert self.client is not None
        r1 = ContinuousR1Solver(self.client)

        total = len(self.files)
        self._ui(self._append_output, "\n" + divider("START"))
        self._ui(self._append_output, f"Processing {total} image(s)…\n")
        self._ui(self._append_output, divider())

        # 1) Extract questions from each image
        all_items: List[QuestionItem] = []
        for idx, image_path in enumerate(self.files, start=1):
            if self.stop_flag.is_set():
                self._ui(self._append_output, "\n🛑 Stopped by user.\n")
                self._ui(self._set_status, "Idle")
                return

            self._ui(self._set_status, f"Vision (image {idx}/{total})")
            self._ui(self._append_output, divider(f"IMAGE {idx}/{total}"))
            self._ui(self._append_output, f"File: {compact_path(image_path)}\n")

            try:
                items = extract_questions_with_vision(self.client, image_path)
            except Exception as e:
                self._ui(self._append_output, f"❌ Vision failed: {e}\n")
                continue

            if not items:
                self._ui(self._append_output, "ℹ️ No questions found.\n")
                continue

            self._ui(self._append_output, f"✅ Extracted {len(items)} question(s).\n")
            all_items.extend(items)

        if not all_items:
            self._ui(self._append_output, "\nNo questions extracted from any images.\n")
            self._ui(self._set_status, "Idle")
            return

        # 2) Solve continuously with R1
        self._ui(self._append_output, "\n" + divider("SOLVING"))
        for i, item in enumerate(all_items, start=1):
            if self.stop_flag.is_set():
                self._ui(self._append_output, "\n🛑 Stopped by user.\n")
                self._ui(self._set_status, "Idle")
                return

            shown_num = item.number if item.number else str(i)
            self._ui(self._set_status, f"Solving #{shown_num} ({i}/{len(all_items)})")

            try:
                solved = r1.solve_one(item)
            except Exception as e:
                self._ui(self._append_output, f"❌ Solve failed for #{shown_num}: {e}\n")
                continue

            number = solved["number"] or shown_num
            qtext = solved["question"].strip()
            letter = solved["answer_letter"].strip()
            atext = solved["answer_text"].strip()

            self._ui(self._append_output, divider(f"#{number}"))
            self._ui(self._append_output, f"Question: {qtext}\n")

            if letter:
                # Bold only the letter
                self._ui(self._append_output, "Answer: ")
                self._ui(self._append_bold, f"{letter}")
                self._ui(self._append_output, f" — {atext}\n")
            else:
                self._ui(self._append_output, f"Answer: {atext}\n")

            self._ui(self._append_output, divider())

        self._ui(self._append_output, "\n" + divider("DONE"))
        self._ui(self._set_status, "Idle")


def main():
    app = VisionSolverApp()
    app.mainloop()


if __name__ == "__main__":
    main()
