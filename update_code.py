import os
import io
import re
import csv
import base64
import shutil
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import Label, Button, Frame, messagebox

from PIL import Image, ImageTk
from deepface import DeepFace

# ================= CONFIGURATION =================
CSV_FILE = "database.csv"       # CSV containing SQL/base64 image strings in `photo` column
TEST_FILE = "test.txt"          # Query image in SQL/base64 format
TEMP_DIR = "decoded_images"

MODELS = ["ArcFace", "Facenet512"]
DETECTOR = "opencv"
METRIC = "euclidean_l2"
# =================================================


def clean_sql_image_string(value: str) -> str:
    """
    Clean SQL-style stored image string.

    Supports:
    - plain base64: /9j/4AAQ...
    - hex: 0xFFD8FFE0...
    - quoted strings / whitespace / newlines
    """
    if not value:
        return ""

    value = str(value).strip().strip('"').strip("'")
    value = value.replace("\n", "").replace("\r", "").replace(" ", "")

    # remove possible data-uri prefix
    if value.startswith("data:image"):
        value = value.split(",", 1)[-1]

    return value


def decode_image_bytes(sql_value: str) -> bytes:
    """
    Decode SQL/base64/hex image data into raw bytes.
    """
    sql_value = clean_sql_image_string(sql_value)

    if not sql_value:
        raise ValueError("Empty image string")

    # HEX format like: 0xFFD8FFE0...
    if sql_value.lower().startswith("0x"):
        hex_part = sql_value[2:]
        return bytes.fromhex(hex_part)

    # Base64 format
    try:
        return base64.b64decode(sql_value, validate=False)
    except Exception as e:
        raise ValueError(f"Could not decode image data: {e}")


def save_sql_image_as_png(sql_value: str, output_path: str) -> str:
    """
    Decode image bytes and save as PNG.
    """
    raw = decode_image_bytes(sql_value)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.save(output_path, format="PNG")
    return output_path


def prepare_query_image(test_file: str, temp_dir: str) -> str:
    """
    Convert query image text file into PNG.
    """
    Path(temp_dir).mkdir(parents=True, exist_ok=True)

    sql_value = Path(test_file).read_text(encoding="utf-8", errors="ignore").strip()
    output_path = os.path.join(temp_dir, "query_image.png")
    return save_sql_image_as_png(sql_value, output_path)


def prepare_dataset_from_csv(csv_file: str, temp_dir: str) -> list[dict]:
    """
    Read database.csv, decode `photo` column into PNG files.

    Returns:
        [
            {
                "id": "...",
                "beneficiary_id": "...",
                "path": "decoded_images/row_1.png"
            },
            ...
        ]
    """
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    dataset = []

    with open(csv_file, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            photo_value = row.get("photo")
            if not photo_value:
                continue

            try:
                file_name = f"row_{idx}_beneficiary_{row.get('beneficiary_id', idx)}.png"
                out_path = os.path.join(temp_dir, file_name)
                save_sql_image_as_png(photo_value, out_path)

                dataset.append({
                    "id": row.get("id", str(idx)),
                    "beneficiary_id": row.get("beneficiary_id", ""),
                    "path": out_path
                })
            except Exception as e:
                print(f"Skipping row {idx}: {e}")

    return dataset


class FaceMatchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Match - SQL Image Support")
        self.root.geometry("900x550")
        self.root.resizable(False, False)

        self.loading_label = Label(
            root,
            text="Decoding SQL images and running face matching... Please wait.",
            font=("Arial", 14)
        )
        self.loading_label.pack(expand=True)

        threading.Thread(target=self.run_matching, daemon=True).start()

    def run_matching(self):
        results = []
        best_match = None
        best_score = float("inf")

        try:
            # recreate temp folder fresh
            if os.path.exists(TEMP_DIR):
                shutil.rmtree(TEMP_DIR)
            os.makedirs(TEMP_DIR, exist_ok=True)

            query_image = prepare_query_image(TEST_FILE, TEMP_DIR)
            dataset = prepare_dataset_from_csv(CSV_FILE, TEMP_DIR)

            if not dataset:
                self.root.after(0, lambda: messagebox.showerror("Error", "No valid images found in CSV."))
                self.root.after(0, self.root.quit)
                return

            print("Running face matching...\n")

            for item in dataset:
                dataset_img = item["path"]
                display_name = f"ID {item['id']} | Beneficiary {item['beneficiary_id']}"
                model_results = []
                all_verified = True

                for model in MODELS:
                    try:
                        r = DeepFace.verify(
                            img1_path=query_image,
                            img2_path=dataset_img,
                            model_name=model,
                            detector_backend=DETECTOR,
                            distance_metric=METRIC,
                            enforce_detection=False
                        )
                        model_results.append({
                            "model": model,
                            "distance": round(r["distance"], 4),
                            "threshold": round(r["threshold"], 4),
                            "verified": r["verified"]
                        })

                        if not r["verified"]:
                            all_verified = False

                    except Exception as e:
                        print(f"Skipped {display_name} [{model}]: {e}")
                        all_verified = False

                if not model_results:
                    continue

                avg_distance = round(sum(m["distance"] for m in model_results) / len(model_results), 4)
                avg_threshold = round(sum(m["threshold"] for m in model_results) / len(model_results), 4)
                similarity = round(max(0, (1 - avg_distance / avg_threshold) * 100), 2) if avg_threshold else 0

                entry = {
                    "name": display_name,
                    "path": dataset_img,
                    "verified": all_verified,
                    "distance": avg_distance,
                    "threshold": avg_threshold,
                    "similarity": similarity,
                    "models": model_results
                }
                results.append(entry)

                status = "MATCH" if all_verified else "NO MATCH"
                print(f"[{status}] {display_name} | Sim: {similarity}% | Dist: {avg_distance} | Thresh: {avg_threshold}")

                if avg_distance < best_score:
                    best_score = avg_distance
                    best_match = display_name

            for r in results:
                r["is_best"] = (r["name"] == best_match)

            results.sort(key=lambda x: (not x["verified"], x["distance"]))

            best_entry = next((entry for entry in results if entry.get("is_best")), None)

            if not best_entry:
                self.root.after(0, lambda: messagebox.showerror("Error", "No match found."))
                self.root.after(0, self.root.quit)
                return

            self.root.after(0, self.display_results, query_image, best_entry)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
            self.root.after(0, self.root.quit)

    def display_results(self, query_image_path, best_entry):
        self.loading_label.destroy()

        header_frame = Frame(self.root, height=50, bg="#f0f0f0")
        header_frame.pack(fill=tk.X, padx=10, pady=10)

        similarity = best_entry.get("similarity", 0)
        distance = best_entry.get("distance", 0)
        threshold = best_entry.get("threshold", 0)
        status = "✅ MATCH" if best_entry.get("verified") else "❌ NO MATCH"

        header_text = (
            f"{status}  |  Similarity: {similarity}%  |  "
            f"Distance: {distance}  |  Threshold: {threshold}"
        )
        label_header = Label(header_frame, text=header_text, font=("Arial", 14), bg="#f0f0f0")
        label_header.pack(expand=True)

        content_frame = Frame(self.root)
        content_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)

        def load_image(path, max_width=300, max_height=350):
            try:
                img = Image.open(path)
                img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(img)
            except Exception as e:
                print(f"Error loading image {path}: {e}")
                return None

        query_img = load_image(query_image_path)
        match_img = load_image(best_entry["path"])

        left_frame = Frame(content_frame)
        left_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10)

        Label(left_frame, text="Primary Image", font=("Arial", 12)).pack()
        panel_primary = Label(left_frame, image=query_img)
        panel_primary.image = query_img
        panel_primary.pack(pady=5)

        right_frame = Frame(content_frame)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10)

        Label(right_frame, text="Best Match from CSV", font=("Arial", 12)).pack()
        panel_match = Label(right_frame, image=match_img)
        panel_match.image = match_img
        panel_match.pack(pady=5)

        info_label = Label(
            self.root,
            text=best_entry["name"],
            font=("Arial", 11),
            fg="blue"
        )
        info_label.pack(pady=5)

        button_frame = Frame(self.root, height=60)
        button_frame.pack(fill=tk.X, padx=10, pady=10)

        Button(button_frame, text="Close", command=self.root.quit, font=("Arial", 12), width=10).pack()

    def cleanup(self):
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceMatchApp(root)

    def on_close():
        app.cleanup()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
