import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import json
import os
import sys

MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'breed_classifier_model.h5')
CLASSES_PATH = os.path.join(MODEL_DIR, 'class_names.json')
IMG_WIDTH, IMG_HEIGHT = 150, 150
WINDOW_TITLE = "AI Breed Identifier"
DEFAULT_GEOMETRY = "800x800"

BG_COLOR = "#1e272e"
FRAME_COLOR = "#2c3e50"
TEXT_COLOR = "#ecf0f1"
HIGHLIGHT_COLOR = "#3498db"
BUTTON_COLOR = "#3498db"
BUTTON_HOVER_COLOR = "#2980b9"
FONT_FAMILY = "Segoe UI"

class ClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(DEFAULT_GEOMETRY)
        self.root.configure(bg=BG_COLOR)
        self.root.minsize(600, 600)

        self.model = None
        self.class_names = None
        
        self.load_resources()
        self.create_widgets()

    def load_resources(self):
        try:
            if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
                messagebox.showerror("Error", "Model or class files not found.\nPlease run 'ineffable.py' first to train the model.")
                self.root.destroy()
                return
            
            self.model = tf.keras.models.load_model(MODEL_PATH)
            with open(CLASSES_PATH, 'r') as f:
                self.class_names = json.load(f)
            print("Model and class names loaded successfully.")
        except Exception as e:
            messagebox.showerror("Loading Error", f"Failed to load model files: {e}")
            self.root.destroy()

    def create_widgets(self):
        main_frame = tk.Frame(self.root, bg=BG_COLOR)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=30, pady=30)

        title_label = tk.Label(main_frame, text="AI Breed Identifier", font=(FONT_FAMILY, 32, "bold"), bg=BG_COLOR, fg=TEXT_COLOR)
        title_label.pack(pady=(0, 25))

        self.image_label = tk.Label(main_frame, text="Your Image Will Appear Here", font=(FONT_FAMILY, 14), 
                                     bg=FRAME_COLOR, relief=tk.SOLID, bd=1, fg=TEXT_COLOR)
        self.image_label.pack(expand=True, fill=tk.BOTH, pady=15)

        results_area = tk.Frame(main_frame, bg=BG_COLOR)
        results_area.pack(fill=tk.X, pady=15)

        self.animal_type_var = tk.StringVar(value="Animal Type: --")
        self.breed_var = tk.StringVar(value="Breed: --")
        self.confidence_var = tk.StringVar(value="Confidence: --")
        self.status_var = tk.StringVar(value="Please select an image file to begin.")
        
        results_area.columnconfigure(0, weight=1)
        results_area.columnconfigure(1, weight=1)

        tk.Label(results_area, textvariable=self.animal_type_var, font=(FONT_FAMILY, 16), bg=BG_COLOR, fg=TEXT_COLOR, anchor="w").grid(row=0, column=0, sticky="ew", padx=5)
        tk.Label(results_area, textvariable=self.breed_var, font=(FONT_FAMILY, 16), bg=BG_COLOR, fg=TEXT_COLOR, anchor="w").grid(row=1, column=0, sticky="ew", padx=5)
        tk.Label(results_area, textvariable=self.confidence_var, font=(FONT_FAMILY, 16, "bold"), bg=BG_COLOR, fg=TEXT_COLOR, anchor="center").grid(row=0, column=1, rowspan=2, sticky="nsew", padx=5)

        status_label = tk.Label(main_frame, textvariable=self.status_var, font=(FONT_FAMILY, 12, "italic"), bg=BG_COLOR, fg=HIGHLIGHT_COLOR)
        status_label.pack(pady=(5, 15))

        select_button = tk.Button(main_frame, text="SELECT IMAGE", font=(FONT_FAMILY, 16, "bold"), 
                                  bg=BUTTON_COLOR, fg='white', relief=tk.FLAT, bd=0, padx=20, pady=10,
                                  activebackground=BUTTON_HOVER_COLOR, activeforeground='white',
                                  command=self.classify_image)
        select_button.pack(fill=tk.X)
        
        select_button.bind("<Enter>", lambda e: e.widget.config(bg=BUTTON_HOVER_COLOR))
        select_button.bind("<Leave>", lambda e: e.widget.config(bg=BUTTON_COLOR))

    def classify_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        try:
            self.animal_type_var.set("Animal Type: --")
            self.breed_var.set("Breed: --")
            self.confidence_var.set("Confidence: --")
            self.status_var.set("Classifying, please wait...")
            self.image_label.config(text="")
            self.root.update_idletasks()

            max_w, max_h = self.image_label.winfo_width(), self.image_label.winfo_height()
            img = Image.open(file_path)
            resample_method = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
            img.thumbnail((max_w - 10, max_h - 10), resample_method)
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo

            img_pred = Image.open(file_path).resize((IMG_WIDTH, IMG_HEIGHT))
            img_array = np.array(img_pred) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = self.model.predict(img_array)
            confidence = np.max(prediction) * 100
            predicted_class_index = np.argmax(prediction)
            
            predicted_label = self.class_names.get(str(predicted_class_index), "Unknown")
            
            parts = predicted_label.split('_')
            breed = parts[0] if parts else "N/A"
            cattle_name = ' '.join(parts[1:]) if len(parts) > 1 else "N/A"

            self.animal_type_var.set(f"Animal Type: {cattle_name.title()}")
            self.breed_var.set(f"Breed: {breed.title()}")
            self.confidence_var.set(f"Confidence: {confidence:.2f}%")
            self.status_var.set("Classification complete.")

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred while processing the image: {e}")
            self.status_var.set("Failed to process image.")
            self.image_label.config(image='')
            self.image_label.config(text="Could not load image")


if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        response = messagebox.askquestion("Model Not Found", 
                                          "The trained model 'breed_classifier_model.h5' was not found.\n"
                                          "You must run 'ineffable.py' to train the model before using this GUI.\n\n"
                                          "Do you want to exit?")
        if response == 'yes':
            sys.exit()

    root = tk.Tk()
    app = ClassifierApp(root)
    root.mainloop()
