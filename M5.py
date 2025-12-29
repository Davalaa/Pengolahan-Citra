import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from scipy.stats import skew, kurtosis, chisquare, pearsonr
from skimage.measure import shannon_entropy

# ----------------------------
# Fungsi bantu
# ----------------------------
def calculate_statistics(image):
    """Hitung skewness, kurtosis, entropy, chi-square dari citra grayscale"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = gray.flatten()

    # Statistik dasar
    skewness = skew(flat)
    kurt = kurtosis(flat)
    entropy = shannon_entropy(gray)

    # Chi-square terhadap distribusi seragam
    hist, _ = np.histogram(flat, bins=256, range=(0, 256))
    expected = np.ones_like(hist) * np.mean(hist)
    chi, _ = chisquare(hist, expected)

    return skewness, kurt, entropy, chi

def calculate_pearson(img1, img2):
    """Hitung korelasi Pearson antara dua citra grayscale"""
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).flatten()
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).flatten()
    min_len = min(len(gray1), len(gray2))
    corr, _ = pearsonr(gray1[:min_len], gray2[:min_len])
    return corr

# ----------------------------
# GUI
# ----------------------------
class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Analisis Citra Digital")

        self.img1 = None
        self.img2 = None

        # Frame tombol
        frm = ttk.Frame(root)
        frm.pack(pady=10)

        ttk.Button(frm, text="Pilih Citra 1", command=self.load_image1).grid(row=0, column=0, padx=5)
        ttk.Button(frm, text="Pilih Citra 2", command=self.load_image2).grid(row=0, column=1, padx=5)
        ttk.Button(frm, text="Hitung Nilai", command=self.process_images).grid(row=0, column=2, padx=5)

        # Label citra
        self.label_img1 = ttk.Label(root, text="Citra 1 belum dipilih")
        self.label_img1.pack()
        self.label_img2 = ttk.Label(root, text="Citra 2 belum dipilih")
        self.label_img2.pack()

        # Output teks
        self.text_output = tk.Text(root, height=10, width=70)
        self.text_output.pack(pady=10)

    def load_image1(self):
        path = filedialog.askopenfilename(title="Pilih Citra Pertama", filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if path:
            self.img1 = cv2.imread(path)
            self.display_image(path, self.label_img1)

    def load_image2(self):
        path = filedialog.askopenfilename(title="Pilih Citra Kedua", filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if path:
            self.img2 = cv2.imread(path)
            self.display_image(path, self.label_img2)

    def display_image(self, path, label):
        img = Image.open(path)
        img.thumbnail((200, 200))
        photo = ImageTk.PhotoImage(img)
        label.config(image=photo, text="")
        label.image = photo

    def process_images(self):
        self.text_output.delete("1.0", tk.END)

        if self.img1 is None:
            messagebox.showerror("Error", "Silakan pilih citra pertama dulu.")
            return

        s, k, e, chi = calculate_statistics(self.img1)
        self.text_output.insert(tk.END, f"=== Citra Pertama ===\n")
        self.text_output.insert(tk.END, f"Skewness  : {s:.4f}\n")
        self.text_output.insert(tk.END, f"Kurtosis  : {k:.4f}\n")
        self.text_output.insert(tk.END, f"Entropy   : {e:.4f}\n")
        self.text_output.insert(tk.END, f"Chi-Square: {chi:.4f}\n\n")

        if self.img2 is not None:
            corr = calculate_pearson(self.img1, self.img2)
            self.text_output.insert(tk.END, f"=== Perbandingan Citra 1 dan 2 ===\n")
            self.text_output.insert(tk.END, f"Pearson Correlation: {corr:.4f}\n")
        else:
            self.text_output.insert(tk.END, "Citra kedua belum dipilih.\n")

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()
