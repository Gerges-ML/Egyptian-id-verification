"""Tkinter desktop app: load an ID image, then verify the holder with the webcam.

Run with:  python -m egyptian_id.gui

The result is an experimental similarity check. It has no liveness / anti-spoofing
protection and must not be used as a real identity-verification decision.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .config import Settings
from .matching import cosine_similarity, decide_face_match
from .nid import national_ids_match
from .pipeline import CardAnalysis, IdPipeline

CAMERA_INDEX = int(os.environ.get("EGID_CAMERA", "0"))
PROCESS_EVERY_N_FRAMES = 3  # face analysis is expensive; skip frames between runs


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.settings = Settings()
        self.pipeline = IdPipeline(self.settings)
        self.analysis: CardAnalysis | None = None
        self.similarities: list[float] = []
        self.capture: cv2.VideoCapture | None = None
        self.deadline = 0.0
        self.frame_count = 0
        self.results: queue.Queue = queue.Queue()

        root.title("Egyptian ID verification (experimental)")
        root.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(root, padding=12)
        frame.grid()

        self.load_button = ttk.Button(frame, text="1. Choose ID image", command=self.choose_image)
        self.load_button.grid(row=0, column=0, sticky="w")
        self.preview = ttk.Label(frame)
        self.preview.grid(row=1, column=0, columnspan=2, pady=8)
        self.info = ttk.Label(frame, text="No ID loaded.", justify="left")
        self.info.grid(row=2, column=0, columnspan=2, sticky="w")

        ttk.Label(frame, text="2. National ID (optional):").grid(row=3, column=0, sticky="w")
        self.nid_entry = ttk.Entry(frame, width=24)
        self.nid_entry.grid(row=3, column=1, sticky="w")

        self.verify_button = ttk.Button(
            frame, text="3. Verify with camera", command=self.start_camera, state="disabled"
        )
        self.verify_button.grid(row=4, column=0, pady=8, sticky="w")
        self.video = ttk.Label(frame)
        self.video.grid(row=5, column=0, columnspan=2)
        self.result = ttk.Label(frame, text="", justify="left", font=("TkDefaultFont", 11, "bold"))
        self.result.grid(row=6, column=0, columnspan=2, sticky="w", pady=8)
        ttk.Label(
            frame,
            text="Experimental similarity check. No liveness detection. Not an identity decision.",
            foreground="#666",
        ).grid(row=7, column=0, columnspan=2, sticky="w")
        self.root.after(100, self.poll)

    # ---- ID loading (background thread so the window stays responsive) ----
    def choose_image(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Could not read that image.")
            return
        self.load_button.state(["disabled"])
        self.verify_button.state(["disabled"])
        self.info.config(text="Analysing the card (the first run loads the models)...")
        threading.Thread(target=self._analyze, args=(image,), daemon=True).start()

    def _analyze(self, image) -> None:
        try:
            self.results.put(("analysis", self.pipeline.analyze_card(image)))
        except Exception as exc:  # shown to the user, not swallowed
            self.results.put(("error", str(exc)))

    def poll(self) -> None:
        try:
            while True:
                kind, payload = self.results.get_nowait()
                if kind == "analysis":
                    self.show_analysis(payload)
                else:
                    self.load_button.state(["!disabled"])
                    self.info.config(text="Analysis failed.")
                    messagebox.showerror("Error", payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def show_analysis(self, analysis: CardAnalysis) -> None:
        self.analysis = analysis
        r = analysis.reading
        self.show_image(self.preview, analysis.card_image, 420)
        lines = [f"Card found: {'yes' if r.card_found else 'no (using the whole image)'}"]
        if r.side == "back":
            lines.append("This looks like the BACK of the card. Please use the front.")
        lines += [f"Name: {r.full_name or '-'}", f"National ID read: {r.national_id or '-'}"]
        if r.national_id_info:
            i = r.national_id_info
            lines.append(f"Well-formed. Born {i.birth_date}, {i.gender}, {i.governorate or '?'}")
        else:
            lines.append("The number read is not a well-formed national ID.")
        if analysis.face_embedding is None:
            lines.append("No portrait face found on the card.")
        self.info.config(text="\n".join(lines))
        self.load_button.state(["!disabled"])
        self.verify_button.state(
            ["!disabled" if analysis.face_embedding is not None else "disabled"]
        )

    # ---- webcam verification ----
    def start_camera(self) -> None:
        self.capture = cv2.VideoCapture(CAMERA_INDEX)
        if not self.capture.isOpened():
            self.capture = None
            messagebox.showerror("Error", "Could not open the camera.")
            return
        self.similarities, self.frame_count = [], 0
        self.deadline = time.time() + self.settings.capture_seconds
        self.verify_button.state(["disabled"])
        self.result.config(text="Look at the camera...")
        self.tick()

    def tick(self) -> None:
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.finish()
            return
        self.frame_count += 1
        if self.frame_count % PROCESS_EVERY_N_FRAMES == 0 and self.analysis is not None:
            face = self.pipeline.faces.best_face(frame)
            if face is not None:
                x1, y1, x2, y2 = face.box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                self.similarities.append(
                    cosine_similarity(self.analysis.face_embedding, face.embedding)
                )
        self.show_image(self.video, frame, 420)
        if time.time() >= self.deadline:
            self.finish()
        else:
            self.root.after(30, self.tick)

    def finish(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        decision = decide_face_match(
            self.similarities, self.settings.face_threshold, self.settings.min_face_frames
        )
        lines = []
        entered = self.nid_entry.get().strip()
        nid_ok = True
        if entered and self.analysis is not None:
            nid_ok = national_ids_match(entered, self.analysis.reading.national_id)
            lines.append(f"ID number: {'matches' if nid_ok else 'DOES NOT match'}")
        if decision.similarity is None:
            lines.append(f"Face: undecided ({decision.reason})")
        else:
            lines.append(f"Face: {decision.reason} (median similarity {decision.similarity:.2f})")
        verdict = decision.matched and nid_ok
        lines.append("Result: consistent" if verdict else "Result: NOT consistent")
        self.result.config(text="\n".join(lines))
        self.verify_button.state(["!disabled"])

    @staticmethod
    def show_image(label: ttk.Label, bgr, max_width: int) -> None:
        h, w = bgr.shape[:2]
        scale = min(1.0, max_width / w)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        label.configure(image=photo)
        label.image = photo  # keep a reference so Tk does not garbage-collect it

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
