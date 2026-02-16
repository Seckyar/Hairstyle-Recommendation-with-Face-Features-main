import tkinter as tk
import subprocess
import sys
def get_started():
    python_exe=sys.executable # app.py ကို background run
    subprocess.Popen(["python", "app.py"])

# main window
root = tk.Tk()
root.title("Face Shape & Hairstyle Recommendation")
root.geometry("900x600")
root.configure(bg="#1d2671")

# title
title = tk.Label(
    root,
    text="Face Shape Detection\n& Hairstyle Recommendation",
    font=("Segoe UI", 26, "bold"),
    fg="white",
    bg="#1d2671",
    justify="center"
)
title.pack(pady=40)

# description
desc = tk.Label(
    root,
    text=(
        "Upload your photo or use a webcam to identify your face shape\n"
        "and get suitable hairstyle recommendations."
    ),
    font=("Segoe UI", 14),
    fg="white",
    bg="#1d2671",
    justify="center"
)
desc.pack(pady=20)

# Get Started button
btn = tk.Button(
    root,
    text="Get Started",
    font=("Segoe UI", 14, "bold"),
    bg="white",
    fg="#c33764",
    padx=30,
    pady=10,
    command=get_started
)
btn.pack(pady=40)

# footer
footer = tk.Label(
    root,
    text="© 2026 Face Shape Project",
    font=("Segoe UI", 10),
    fg="white",
    bg="#1d2671"
)
footer.pack(side="bottom", pady=20)

root.mainloop()