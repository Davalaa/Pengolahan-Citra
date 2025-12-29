import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk

# ===== Fungsi bantu =====

def show_histogram_rgb(image):
    colors = ('b', 'g', 'r')
    plt.figure(figsize=(6,4))
    for i, col in enumerate(colors):
        hist = cv2.calcHist([image], [i], None, [256], [0,256])
        plt.plot(hist, color=col)
        print(f"Channel {col.upper()} Histogram:\n", hist.T)
    plt.title("Histogram RGB")
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")
    plt.show()

def show_histogram_gray(gray):
    hist = cv2.calcHist([gray], [0], None, [256], [0,256])
    plt.figure(figsize=(6,4))
    plt.plot(hist, color='black')
    plt.title("Histogram Grayscale")
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")
    plt.show()
    print("Histogram Grayscale:\n", hist.T)
    return hist

def find_two_peaks_threshold(hist):
    hist = hist.ravel()
    peaks = np.argsort(hist)[-2:]  # ambil 2 puncak tertinggi
    peaks = np.sort(peaks)
    threshold = int((peaks[0] + peaks[1]) / 2)

    # Visualisasi
    plt.figure(figsize=(6,4))
    plt.plot(hist, color='black')
    plt.axvline(threshold, color='red', linestyle='--', label=f'T={threshold}')
    plt.scatter(peaks, hist[peaks], color='blue', s=80, label='Puncak')
    plt.legend()
    plt.title("Histogram + Dua Puncak")
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")
    plt.show()

    print(f"Puncak histogram: {peaks[0]}, {peaks[1]} → Threshold = {threshold}")
    return threshold

def apply_threshold(gray, threshold):
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return binary

def manual_hist_equalize(img, L=256):
    hist = np.bincount(img.ravel(), minlength=L).astype(np.float64)
    cdf = np.cumsum(hist) / img.size
    cdf_min = cdf[np.nonzero(cdf)][0]
    mapping = np.floor((cdf - cdf_min) / (1 - cdf_min) * (L - 1))
    mapping = np.clip(mapping, 0, L-1).astype(np.uint8)
    equalized = mapping[img]

    # Plot histogram sebelum dan sesudah
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.hist(img.ravel(), bins=256, range=[0,256], color='gray')
    plt.title("Histogram Asli")
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")

    plt.subplot(1,2,2)
    plt.hist(equalized.ravel(), bins=256, range=[0,256], color='gray')
    plt.title("Histogram Setelah Equalization")
    plt.xlabel("Intensitas")
    plt.ylabel("Frekuensi")

    plt.tight_layout()
    plt.show()

    print("\nHistogram Asli:")
    print(np.bincount(img.ravel(), minlength=L))
    print("\nHistogram Setelah Equalization:")
    print(np.bincount(equalized.ravel(), minlength=L))

    return equalized


def display_image(image, label, max_size=(250,250)):
    if len(image.shape) == 2:
        img_display = Image.fromarray(image)
    else:
        img_display = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    img_display.thumbnail(max_size)
    tk_image = ImageTk.PhotoImage(img_display)
    label.config(image=tk_image)
    label.image = tk_image


# ======== Proses utama GUI ========

def open_image():
    global img, gray
    file_path = filedialog.askopenfilename(filetypes=[("Image files","*.jpg;*.jpeg;*.png;*.bmp")])
    if not file_path:
        return
    img = cv2.imread(file_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    display_image(img, lbl_original)
    display_image(gray, lbl_gray)
    show_histogram_rgb(img)
    hist_gray = show_histogram_gray(gray)

def process_threshold_equalization():
    global gray

    # --- Step 1: Cari 2 puncak dan threshold ---
    hist = cv2.calcHist([gray],[0],None,[256],[0,256])
    threshold = find_two_peaks_threshold(hist)
    binary = apply_threshold(gray, threshold)

    # tampilkan hasil threshold
    display_image(binary, lbl_binary)

    # --- Step 2: Histogram Equalization manual ---
    equalized = manual_hist_equalize(gray)
    display_image(equalized, lbl_equalized)


# ======== GUI SETUP ========

root = Tk()
root.title("Thresholding Dua Puncak & Histogram Equalization")
root.geometry("1000x650")
root.configure(bg="#f5f5f5")

title_label = Label(root, text="Thresholding Dua Puncak dan Histogram Equalization (Uniform)",
                    font=("Arial", 15, "bold"), bg="#f5f5f5")
title_label.pack(pady=10)

frame_btn = Frame(root, bg="#f5f5f5")
frame_btn.pack(pady=5)

Button(frame_btn, text="Pilih Gambar", command=open_image, bg="#4CAF50", fg="white", width=15).grid(row=0, column=0, padx=10)
Button(frame_btn, text="Proses Threshold + Equalization", command=process_threshold_equalization,
       bg="#2196F3", fg="white", width=30).grid(row=0, column=1, padx=10)

# Frame tampilan citra
frame_img = Frame(root, bg="#f5f5f5")
frame_img.pack(pady=10)

lbl_original = Label(frame_img, text="Citra Asli (RGB)", bg="#cccccc", width=250, height=250)
lbl_original.grid(row=0, column=0, padx=10, pady=10)

lbl_gray = Label(frame_img, text="Grayscale", bg="#cccccc", width=250, height=250)
lbl_gray.grid(row=0, column=1, padx=10, pady=10)

lbl_binary = Label(frame_img, text="Hasil Thresholding", bg="#cccccc", width=250, height=250)
lbl_binary.grid(row=1, column=0, padx=10, pady=10)

lbl_equalized = Label(frame_img, text="Equalization (Uniform)", bg="#cccccc", width=250, height=250)
lbl_equalized.grid(row=1, column=1, padx=10, pady=10)

root.mainloop()
