import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

# =============== FUNGSI DASAR =============== #
def open_image():
    global img, img2, h, w
    path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
    if path:
        img = cv2.imread(path)
        img2 = cv2.imread(path)  # duplikat untuk operasi aritmetika & boolean
        img2 = cv2.resize(img2, (img.shape[1], img.shape[0]))
        h, w, _ = img.shape
        label_info.config(text=f"Gambar dimuat: {w}x{h}")
        messagebox.showinfo("Berhasil", "Gambar berhasil dimuat!")

def show_rgb():
    if img is None:
        messagebox.showerror("Error", "Silakan buka gambar dulu.")
        return
    try:
        x = int(entry_x.get())
        y = int(entry_y.get())
        if x < 0 or x >= w or y < 0 or y >= h:
            messagebox.showerror("Error", f"Koordinat di luar batas gambar! Ukuran: {w}x{h}")
            return
        b, g, r = img[y, x]
        label_rgb.config(text=f"X={x}, Y={y} → R={r}, G={g}, B={b}", fg="green")

        img_display = img.copy()
        cv2.circle(img_display, (x, y), 5, (0, 255, 255), -1)
        cv2.putText(img_display, f"R={r},G={g},B={b}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Nilai RGB", img_display)
    except:
        messagebox.showerror("Error", "Masukkan angka valid untuk X dan Y!")

# =============== FUNGSI TUGAS M3 =============== #
def show_grayscale():
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Citra Grayscale", gray)

def show_binary():
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    cv2.imshow("Citra Biner", binary)

def show_brightening():
    bright = cv2.convertScaleAbs(img, alpha=1, beta=50)
    cv2.imshow("Image Brightening", bright)

def show_arithmetic():
    add_img = cv2.add(img, img2)
    sub_img = cv2.subtract(img, img2)
    mul_img = cv2.multiply(img, img2)

    cv2.imshow("Aritmetika - Penjumlahan", add_img)
    cv2.imshow("Aritmetika - Pengurangan", sub_img)
    cv2.imshow("Aritmetika - Perkalian", mul_img)

def show_boolean():
    and_img = cv2.bitwise_and(img, img2)
    or_img = cv2.bitwise_or(img, img2)
    xor_img = cv2.bitwise_xor(img, img2)

    cv2.imshow("Boolean - AND", and_img)
    cv2.imshow("Boolean - OR", or_img)
    cv2.imshow("Boolean - XOR", xor_img)

def show_geometric():
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    flip_h = cv2.flip(img, 1)
    flip_v = cv2.flip(img, 0)

    cv2.imshow("Rotasi 90 Derajat", rotated)
    cv2.imshow("Flipping Horizontal", flip_h)
    cv2.imshow("Flipping Vertikal", flip_v)

# =============== GUI TKINTER =============== #
root = tk.Tk()
root.title("Aplikasi Pengolahan Citra - M3")
root.geometry("520x600")
root.resizable(False, False)

# Variabel global
img = None
img2 = None
h, w = 0, 0

# Judul
tk.Label(root, text="📷 Aplikasi Pengolahan Citra - M3", font=("Arial", 14, "bold")).pack(pady=10)

# Info gambar
label_info = tk.Label(root, text="Belum ada gambar dimuat", font=("Arial", 10))
label_info.pack(pady=5)

# Tombol buka gambar
tk.Button(root, text="📂 Buka Gambar", command=open_image,
          bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), width=20).pack(pady=5)

# Frame input RGB
frame = tk.Frame(root)
frame.pack(pady=15)
tk.Label(frame, text="X:", font=("Arial", 10)).grid(row=0, column=0, padx=5)
entry_x = tk.Entry(frame, width=10)
entry_x.grid(row=0, column=1)
tk.Label(frame, text="Y:", font=("Arial", 10)).grid(row=0, column=2, padx=5)
entry_y = tk.Entry(frame, width=10)
entry_y.grid(row=0, column=3)
tk.Button(frame, text="Tampilkan RGB", command=show_rgb, bg="#2196F3", fg="white").grid(row=0, column=4, padx=10)

label_rgb = tk.Label(root, text="Nilai RGB akan muncul di sini.", font=("Arial", 10, "italic"))
label_rgb.pack(pady=5)

# Tombol operasi citra
tk.Label(root, text="🧩 Operasi Citra", font=("Arial", 12, "bold")).pack(pady=10)

btns = [
    ("1️⃣ Citra Grayscale", show_grayscale),
    ("2️⃣ Citra Biner", show_binary),
    ("3️⃣ Image Brightening", show_brightening),
    ("4️⃣ Operasi Aritmetika (+, -, *)", show_arithmetic),
    ("5️⃣ Operasi Boolean (AND, OR, XOR)", show_boolean),
    ("6️⃣ Operasi Geometri (Rotasi & Flipping)", show_geometric)
]

for text, cmd in btns:
    tk.Button(root, text=text, command=cmd, width=40,
              bg="#607D8B", fg="white", font=("Arial", 10)).pack(pady=4)

# Exit
tk.Button(root, text="❌ Keluar", command=root.destroy, bg="#E53935", fg="white",
          font=("Arial", 10, "bold"), width=20).pack(pady=20)

root.mainloop()
cv2.destroyAllWindows()
