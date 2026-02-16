import cv2
from tkinter import Tk, filedialog, Button, Label, Canvas, NW, StringVar, OptionMenu, Scrollbar, Frame, LEFT, RIGHT, BOTH, TOP
from PIL import Image, ImageTk
import numpy as np
import os

from modules.face_detector import get_landmarks
from modules.face_shape import classify_face_shape
from modules.hairstyle import recommend_hairstyle
from modules.measurements import estimate_hairline


class FaceAnalyzerApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Face Shape & Hairstyle Recommender")
        self.master.geometry("1200x750")
        self.cv_image = None
        self.master.state('zoomed')

        # -------------------- Navigation Bar --------------------
        self.navbar = Frame(master, bg="#2D9966", height=100, pady=25)
        self.navbar.pack(side=TOP, fill="x")

        Button(self.navbar, text="Exit", bg="#2D9966", fg="white", bd=0,
               font=("Times New Roman", 15, "bold"), command=self.master.quit).pack(side=RIGHT, padx=10)
        Button(self.navbar, text="💇 Analyzer", bg="#2D9966", fg="white", bd=0,
               font=("Times New Roman", 15, "bold"), command=self.show_analyzer).pack(side=RIGHT, padx=10)
        Button(self.navbar, text="🏠 Home", bg="#2D9966", fg="white", bd=0,
               font=("Times New Roman", 15, "bold"), command=self.show_home).pack(side=RIGHT, padx=10)

        # -------------------- Home Frame --------------------
        self.home_frame = Frame(master, bg="#B9F8CF")
        self.home_frame.pack(fill=BOTH, expand=True)

        left_frame = Frame(self.home_frame, bg="#B9F8CF")
        left_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=50, pady=250)

        Label(left_frame, text="💇 Hairstyle Recommendation & Face Detection",
              font=("Helvetica", 24, "bold"), bg="#B9F8CF").pack(pady=(0, 20))

        Label(left_frame, text="Upload your photo or take one to detect your face shape\n"
                               "and get hairstyle suggestions",
              font=("Helvetica", 14), bg="#B9F8CF").pack(pady=(0, 40))

        Button(left_frame, text="Get Started ➜", font=("Times New Roman", 14, "bold"),
               bg="#2D9966", fg="white", padx=30, pady=10,
               command=self.show_analyzer).pack()

        right_frame = Frame(self.home_frame, bg="#B9F8CF")
        right_frame.pack(side=RIGHT, fill=BOTH, expand=True, padx=50, pady=150)

        img_path = os.path.join("image", "man1.jpg")
        if os.path.exists(img_path):
            img = Image.open(img_path)
            img = img.resize((400, 400), Image.Resampling.LANCZOS)
            self.home_img = ImageTk.PhotoImage(img)
            Label(right_frame, image=self.home_img, bg="#B9F8CF").pack()
        else:
            Label(right_frame, text="Image not found!", font=("Helvetica", 14, "bold"), bg="#B9F8CF").pack()

        # -------------------- Analyzer Frame --------------------
        self.analyzer_frame = Frame(master, bg="#B9F8CF")

        # Scrollable Setup
        self.canvas_container = Canvas(self.analyzer_frame, bg="#B9F8CF", highlightthickness=0)
        self.scrollbar = Scrollbar(self.analyzer_frame, orient="vertical", command=self.canvas_container.yview)
        self.scrollable_frame = Frame(self.canvas_container, bg="#B9F8CF")
        self.canvas_window = self.canvas_container.create_window((0, 0), window=self.scrollable_frame, anchor="nw")

        def on_canvas_configure(event):
            canvas_width = event.width
            self.canvas_container.itemconfig(self.canvas_window, width=canvas_width)
            self.canvas_container.configure(scrollregion=self.canvas_container.bbox("all"))

        self.canvas_container.bind("<Configure>", on_canvas_configure)
        self.canvas_container.configure(yscrollcommand=self.scrollbar.set)
        self.canvas_container.pack(side="left", fill=BOTH, expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas_container.bind_all("<MouseWheel>", self._on_mousewheel)

        # ----- Title -----
        title = Label(self.scrollable_frame, text="Face Shape & Hairstyle Recommender",
                      font=("Helvetica", 20, "bold"), bg="#B9F8CF")
        title.pack(pady=(20, 5))

        subtitle = Label(self.scrollable_frame, text="Upload a photo or take one, then get hairstyle suggestions",
                         font=("Helvetica", 11), fg="gray", bg="#B9F8CF")
        subtitle.pack(pady=(0, 20))

        # ----- Image Frame -----
        self.image_frame = Frame(self.scrollable_frame, bd=2, relief="groove", padx=10, pady=10, bg="#B9F8CF")
        self.image_frame.pack(pady=10, padx=20)

        self.label = Label(self.image_frame, text="No image selected", font=("Helvetica", 11), bg="#B9F8CF")
        self.label.pack(pady=5)

        self.canvas = Canvas(self.image_frame, width=640, height=480, bg="#F0FDF4", highlightthickness=0)
        self.canvas.pack(pady=5)

        # ----- Buttons -----
        self.button_frame = Frame(self.scrollable_frame, pady=10, bg="#f0f0f0")
        self.button_frame.pack(pady=10)

        self.btn_select = Button(self.button_frame, text="📁 Select Image", width=20, command=self.select_image)
        self.btn_select.grid(row=0, column=0, padx=10, pady=5)

        self.btn_photo = Button(self.button_frame, text="📸 Take Photo", width=20, command=self.take_photo)
        self.btn_photo.grid(row=0, column=1, padx=10, pady=5)

        self.btn_analyze = Button(self.button_frame, text="✨ Recommend Hairstyle", width=42, command=self.analyze_face)
        self.btn_analyze.grid(row=1, column=0, columnspan=2, pady=10)

        # ----- Options -----
        self.options_frame = Frame(self.scrollable_frame, bd=2, relief="groove", padx=15, pady=15, bg="#ffffff")
        self.options_frame.pack(pady=15, padx=20)

        Label(self.options_frame, text="Style Preferences", font=("Helvetica", 12, "bold"), bg="#ffffff").grid(row=0, column=0, columnspan=2, pady=(0,10))

        self.vars = {
            "Style Category": StringVar(value="Male"),
            "Hair Length": StringVar(value="Medium"),
            "Hair Texture": StringVar(value="Straight"),
            "Hair Thickness": StringVar(value="Medium")
        }

        configs = [("Style Category:", "Style Category", ["Male", "Female"]),
                   ("Hair Length:", "Hair Length", ["Short", "Medium", "Long"]),
                   ("Hair Texture:", "Hair Texture", ["Straight", "Wavy", "Curly"]),
                   ("Hair Thickness:", "Hair Thickness", ["Thin", "Medium", "Thick"])]

        for i, (lbl, key, opts) in enumerate(configs, 1):
            Label(self.options_frame, text=lbl, anchor="w", bg="#ffffff").grid(row=i, column=0, sticky="w", pady=5)
            OptionMenu(self.options_frame, self.vars[key], *opts).grid(row=i, column=1, pady=5, sticky="ew")
        self.options_frame.columnconfigure(1, minsize=200)

        self.gender_style = self.vars["Style Category"]
        self.hair_length = self.vars["Hair Length"]
        self.hair_texture = self.vars["Hair Texture"]
        self.hair_thickness = self.vars["Hair Thickness"]

        # ----- Result -----
        self.result_frame = Frame(self.scrollable_frame, bd=2, relief="groove", padx=10, pady=10, bg="#ffffff")
        self.result_frame.pack(pady=(50, 500), padx=50)

        Label(self.result_frame, text="Results", font=("Helvetica", 12, "bold"), bg="#ffffff").pack()
        self.result_label = Label(self.result_frame, text="Analysis results will appear here.",
                                  justify="center", font=("Helvetica", 11), bg="#ffffff", wraplength=600)
        self.result_label.pack(pady=15)

        # ⭐️ row_frame (IMPORTANT)
        self.row_frame = Frame(self.result_frame, bg="#ffffff")
        self.row_frame.pack(pady=10)

    # ------------------- Navigation -------------------
    def show_home(self):
        self.analyzer_frame.pack_forget()
        self.home_frame.pack(fill=BOTH, expand=True)

    def show_analyzer(self):
        self.home_frame.pack_forget()
        self.analyzer_frame.pack(fill=BOTH, expand=True)

    # ------------------- Scroll -------------------
    def _on_mousewheel(self, event):
        self.canvas_container.yview_scroll(int(-1 * (event.delta / 120)), "units")

    # -------------------- Clear Results --------------------
    def _clear_results(self):
        self.result_label.config(
            text="Analysis results will appear here.",
            fg="black"
        )
        for widget in self.row_frame.winfo_children():
            widget.destroy()

    # ------------------- Image & Analysis -------------------
    """def _clear_results(self):
        self.result_label.config(text="Analysis results will appear here.", fg="black")
        # remove previous hairstyle images
        for widget in self.result_frame.winfo_children():
            if getattr(widget, "is_hairstyle", False):
                widget.destroy()"""

    def select_image(self):
        self.image_path = filedialog.askopenfilename(title="Select a face image",
                                                     filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not self.image_path:
            return
        self.cv_image = cv2.imread(self.image_path)
        self._clear_results()
        self.show_image(self.cv_image)
        self.label.config(text=f"Selected: {os.path.basename(self.image_path)}")

    def take_photo(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.label.config(text="Cannot access webcam!")
            return
        self.label.config(text="Press 'Space' to capture photo, 'Esc' to cancel.")
        while True:
            ret, frame = cap.read()
            if not ret: continue
            cv2.imshow("Press Space to Capture", frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC
                cap.release()
                cv2.destroyAllWindows()
                break
            elif key % 256 == 32:  # SPACE
                self.cv_image = frame
                cap.release()
                cv2.destroyAllWindows()
                self._clear_results()
                self.show_image(self.cv_image)
                self.label.config(text="Photo captured! Ready for analysis.")
                break

    def analyze_face(self):
        if self.cv_image is None:
            self.label.config(text="Please select an image first!")
            return
        landmarks = get_landmarks(self.cv_image)
        if not landmarks:
            self.result_label.config(text="No face detected. Please Try again", fg="red")
            return



        #self.result_label.config(fg="black")
        shape = classify_face_shape(landmarks)
        styles = recommend_hairstyle(
            shape,
            self.gender_style.get(),
            self.hair_texture.get(),
            self.hair_thickness.get(),
            self.hair_length.get()
        )
        self._clear_results()

        image_copy = self.cv_image.copy()
        hairline = estimate_hairline(landmarks)
        chin = landmarks[152]

        # cv2.circle(image_copy, hairline, 5, (0, 255, 255), -1) # Hairline
        cv2.line(image_copy, hairline, chin, (0, 255, 0), 2)# Face height
        # Reference lines
        cv2.line(image_copy, landmarks[54], landmarks[284], (255, 0, 0), 2)  # Forehead
        cv2.line(image_copy, landmarks[116], landmarks[345], (0, 255, 0), 2)  # Cheeks
        cv2.line(image_copy, landmarks[172], landmarks[397], (0, 0, 255), 2)  # Jaw width
        # Landmarks & Jawline
        jaw_indices = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
        jaw_points = [tuple(landmarks[i]) for i in jaw_indices]
        cv2.polylines(image_copy, [np.array(jaw_points)], False, (255, 255, 0), 2)


        self.show_image(image_copy)

        # Display recommended hairstyles

        for hs in styles:
            item = Frame(self.row_frame, bg="#ffffff")
            item.pack(side=LEFT, padx=10)

            if os.path.exists(hs["image"]):
                img = Image.open(hs["image"])
                img.thumbnail((300, 300))  # Keeps aspect ratio
                photo = ImageTk.PhotoImage(img) 
                lbl = Label(item, image=photo, bg="#ffffff")
                lbl.image = photo
                lbl.pack()

            Label(item, text=hs["name"], bg="#ffffff").pack(pady=5)

        self.result_label.config(text=f"Detected Face Shape: {shape}")
        

    def show_image(self, cv_image):
        image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        w, h = pil_image.size
        canvas_w, canvas_h = 640, 480
        ratio = min(canvas_w / w, canvas_h / h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(pil_image)
        self.canvas.delete("all")
        x, y = (canvas_w - new_w)//2, (canvas_h - new_h)//2
        self.canvas.create_image(x, y, anchor=NW, image=self.tk_image)

        # Display recommended hairstyles


if __name__ == "__main__":
    root = Tk()
    app = FaceAnalyzerApp(root)
    root.mainloop()
