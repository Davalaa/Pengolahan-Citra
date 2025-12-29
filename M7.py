import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

# Load gambar ke dalam GUI
def load_image():
    global img, img_gray

    path = filedialog.askopenfilename(
        filetypes=[("Image Files", ".png;.jpg;.jpeg;.bmp")]
    )

    if not path:
        return

    img = cv2.imread(path)
    if img is None:
        print("Gagal membaca gambar:", path)
        return

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    show_image(img_original_label, img)
    show_matrix_table(matrix_original_frame, img_gray)

# Tampilkan gambar di label Tkinter
def show_image(label_widget, cv_img, max_size=600):
    h, w = cv_img.shape[:2]
    scale = min(max_size / w, max_size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(cv_img, (new_w, new_h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    im_pil = Image.fromarray(rgb)
    imgtk = ImageTk.PhotoImage(image=im_pil)

    label_widget.imgtk = imgtk
    label_widget.configure(image=imgtk)

# Tampilkan matriks grayscale ke dalam tabel Treeview
def show_matrix_table(frame, matrix):
    for widget in frame.winfo_children():
        widget.destroy()

    rows, cols = matrix.shape

    scroll_y = Scrollbar(frame, orient="vertical")
    scroll_x = Scrollbar(frame, orient="horizontal")

    tree = ttk.Treeview(
        frame,
        columns=[str(i) for i in range(cols)],
        show="headings",
        yscrollcommand=scroll_y.set,
        xscrollcommand=scroll_x.set
    )

    scroll_y.configure(command=tree.yview)
    scroll_x.configure(command=tree.xview)

    scroll_y.pack(side="right", fill="y")
    scroll_x.pack(side="bottom", fill="x")

    for i in range(cols):
        tree.heading(str(i), text=str(i))
        tree.column(str(i), width=40, anchor="center")

    for r in range(rows):
        row_vals = [int(matrix[r, c]) for c in range(cols)]
        tree.insert("", "end", values=row_vals)

    tree.pack(fill="both", expand=True)

# =================== Deteksi Tepi ====================
def detect_sobel():
    if img_gray is None:
        return
    sobel = cv2.Sobel(img_gray, cv2.CV_64F, 1, 1, ksize=3)
    sobel = cv2.convertScaleAbs(sobel)

    show_image(img_result_label, cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR))
    show_matrix_table(matrix_result_frame, sobel)

def detect_prewitt():
    if img_gray is None:
        return

    kernelx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
    kernely = kernelx.T

    prewitt_x = cv2.filter2D(img_gray, -1, kernelx)
    prewitt_y = cv2.filter2D(img_gray, -1, kernely)

    prewitt = prewitt_x + prewitt_y

    show_image(img_result_label, cv2.cvtColor(prewitt, cv2.COLOR_GRAY2BGR))
    show_matrix_table(matrix_result_frame, prewitt)

def detect_laplacian():
    if img_gray is None:
        return
    lap = cv2.Laplacian(img_gray, cv2.CV_64F)
    lap = cv2.convertScaleAbs(lap)

    show_image(img_result_label, cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR))
    show_matrix_table(matrix_result_frame, lap)

def detect_canny():
    if img_gray is None:
        return
    canny = cv2.Canny(img_gray, 100, 200)

    show_image(img_result_label, cv2.cvtColor(canny, cv2.COLOR_GRAY2RGB))
    show_matrix_table(matrix_result_frame, canny)

# =================== GUI ====================

root = Tk()
root.title("Program Deteksi Tepi - Sobel, Prewitt, Laplacian, Canny")
root.geometry("1200x750")

img = None
img_gray = None

btn_load = Button(root, text="Load Image", command=load_image, width=20)
btn_load.pack(pady=10)

frame_images = Frame(root)
frame_images.pack()

Label(frame_images, text="Gambar Asli").grid(row=0, column=0)
img_original_label = Label(frame_images)
img_original_label.grid(row=1, column=0, padx=10)

Label(frame_images, text="Hasil Deteksi Tepi").grid(row=0, column=1)
img_result_label = Label(frame_images)
img_result_label.grid(row=1, column=1, padx=10)

frame_buttons = Frame(root)
frame_buttons.pack(pady=10)

Button(frame_buttons, text="Sobel", command=detect_sobel, width=15).grid(row=0, column=0, padx=5)
Button(frame_buttons, text="Prewitt", command=detect_prewitt, width=15).grid(row=0, column=1, padx=5)
Button(frame_buttons, text="Laplacian", command=detect_laplacian, width=15).grid(row=0, column=2, padx=5)
Button(frame_buttons, text="Canny", command=detect_canny, width=15).grid(row=0, column=3, padx=5)

frame_matrix = Frame(root)
frame_matrix.pack(fill="both", expand=True, pady=10)

Label(frame_matrix, text="Matriks Gambar Asli").grid(row=0, column=0)
Label(frame_matrix, text="Matriks Hasil Deteksi").grid(row=0, column=1)

matrix_original_frame = Frame(frame_matrix, width=500, height=300, bg="white")
matrix_original_frame.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")

matrix_result_frame = Frame(frame_matrix, width=500, height=300, bg="white")
matrix_result_frame.grid(row=1, column=1, padx=10, pady=5, sticky="nsew")

frame_matrix.grid_columnconfigure(0, weight=1)
frame_matrix.grid_columnconfigure(1, weight=1)
frame_matrix.grid_rowconfigure(1, weight=1)

root.mainloop()
