import os
import tkinter as tk
from tkinter import Label, Button, Frame, messagebox
from PIL import Image, ImageTk
from deepface import DeepFace
import threading

# ================= CONFIGURATION =================
dataset_path = "dataset"
query_image = "Test2.png"
MODELS = ["ArcFace", "Facenet512"]
DETECTOR = "opencv"
METRIC = "euclidean_l2"
# =================================================

class FaceMatchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Match - Real Time")
        self.root.geometry("800x500")
        self.root.resizable(False, False)

        # Show loading message while matching
        self.loading_label = Label(root, text="Running face matching... Please wait.", font=("Arial", 14))
        self.loading_label.pack(expand=True)

        # Run matching in a separate thread to keep GUI responsive
        threading.Thread(target=self.run_matching, daemon=True).start()

    def run_matching(self):
        """Run face matching (same logic as original script) and then display results."""
        results = []
        best_match = None
        best_score = float("inf")

        print("Running face matching...\n")

        for img_name in sorted(os.listdir(dataset_path)):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            dataset_img = os.path.join(dataset_path, img_name)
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
                    print(f"  Skipped {img_name} [{model}]: {e}")
                    all_verified = False

            if not model_results:
                continue

            avg_distance = round(sum(m["distance"] for m in model_results) / len(model_results), 4)
            avg_threshold = round(sum(m["threshold"] for m in model_results) / len(model_results), 4)
            similarity = round(max(0, (1 - avg_distance / avg_threshold) * 100), 2)

            entry = {
                "name": img_name,
                "path": dataset_img,
                "verified": all_verified,
                "distance": avg_distance,
                "threshold": avg_threshold,
                "similarity": similarity,
                "models": model_results
            }
            results.append(entry)

            status = "MATCH" if all_verified else "NO MATCH"
            print(f"[{status}] {img_name} | Sim: {similarity}% | Dist: {avg_distance} | Thresh: {avg_threshold}")

            if avg_distance < best_score:
                best_score = avg_distance
                best_match = img_name

        # Mark best match
        for r in results:
            r["is_best"] = (r["name"] == best_match)

        results.sort(key=lambda x: (not x["verified"], x["distance"]))

        # Find best entry
        best_entry = None
        for entry in results:
            if entry.get("is_best"):
                best_entry = entry
                break

        if not best_entry:
            self.root.after(0, lambda: messagebox.showerror("Error", "No match found."))
            self.root.after(0, self.root.quit)
            return

        # Update GUI with results (must be done in main thread)
        self.root.after(0, self.display_results, best_entry)

    def display_results(self, best_entry):
        """Display the query and best match images with info."""
        # Clear loading message
        self.loading_label.destroy()

        # Header with similarity info
        header_frame = Frame(self.root, height=50, bg="#f0f0f0")
        header_frame.pack(fill=tk.X, padx=10, pady=10)

        similarity = best_entry.get("similarity", 0)
        distance = best_entry.get("distance", 0)
        threshold = best_entry.get("threshold", 0)
        status = "✅ MATCH" if best_entry.get("verified") else "❌ NO MATCH"

        header_text = f"{status}  |  Similarity: {similarity}%  |  Distance: {distance}  |  Threshold: {threshold}"
        label_header = Label(header_frame, text=header_text, font=("Arial", 14), bg="#f0f0f0")
        label_header.pack(expand=True)

        # Main content: two images side by side
        content_frame = Frame(self.root)
        content_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)

        # Load and resize images
        def load_image(path, max_width=300, max_height=350):
            try:
                img = Image.open(path)
                img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(img)
            except Exception as e:
                print(f"Error loading image {path}: {e}")
                return None

        query_img = load_image(query_image)
        match_img = load_image(best_entry["path"])

        # Left side: Primary image
        left_frame = Frame(content_frame)
        left_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10)

        label_primary = Label(left_frame, text="Primary Image", font=("Arial", 12))
        label_primary.pack()

        panel_primary = Label(left_frame, image=query_img)
        panel_primary.image = query_img
        panel_primary.pack(pady=5)

        # Right side: Matched image
        right_frame = Frame(content_frame)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10)

        label_match = Label(right_frame, text="Image from Match List", font=("Arial", 12))
        label_match.pack()

        panel_match = Label(right_frame, image=match_img)
        panel_match.image = match_img
        panel_match.pack(pady=5)

        # Bottom: Close button
        button_frame = Frame(self.root, height=60)
        button_frame.pack(fill=tk.X, padx=10, pady=10)

        btn_close = Button(button_frame, text="Close", command=self.root.quit, font=("Arial", 12), width=10)
        btn_close.pack()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceMatchApp(root)
    root.mainloop()