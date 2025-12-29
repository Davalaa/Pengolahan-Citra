import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import os
import math

# --- Steganography helper functions ---

def _int_to_bits(n, bit_length):
    return [(n >> i) & 1 for i in range(bit_length-1, -1, -1)]

def _bits_to_int(bits):
    n = 0
    for b in bits:
        n = (n << 1) | b
    return n


def embed_text_in_image(image: Image.Image, text: str) -> Image.Image:
    # Convert message to bytes and build bits: 32-bit length header then message bits
    data = text.encode('utf-8')
    length = len(data)
    header_bits = _int_to_bits(length, 32)
    message_bits = []
    for byte in data:
        message_bits += _int_to_bits(byte, 8)
    all_bits = header_bits + message_bits

    w, h = image.size
    max_bits = w * h * 3
    if len(all_bits) > max_bits:
        raise ValueError(f"Message too long for chosen image. Capacity: {max_bits//8 - 4} bytes")

    pixels = list(image.getdata())
    new_pixels = []
    bit_idx = 0

    for px in pixels:
        r, g, b = px[:3]
        r_new, g_new, b_new = r, g, b
        for channel in range(3):
            if bit_idx < len(all_bits):
                if channel == 0:
                    r_new = (r & ~1) | all_bits[bit_idx]
                elif channel == 1:
                    g_new = (g & ~1) | all_bits[bit_idx]
                else:
                    b_new = (b & ~1) | all_bits[bit_idx]
                bit_idx += 1
        # keep alpha if present
        if len(px) == 4:
            new_pixels.append((r_new, g_new, b_new, px[3]))
        else:
            new_pixels.append((r_new, g_new, b_new))

    stego = Image.new(image.mode, image.size)
    stego.putdata(new_pixels)
    return stego


def extract_text_from_image(image: Image.Image) -> str:
    pixels = list(image.getdata())
    bits = []
    for px in pixels:
        r, g, b = px[:3]
        bits.append(r & 1)
        bits.append(g & 1)
        bits.append(b & 1)

    # first 32 bits is length in bytes
    header_bits = bits[:32]
    length = _bits_to_int(header_bits)
    total_message_bits = length * 8
    message_bits = bits[32:32 + total_message_bits]
    if len(message_bits) < total_message_bits:
        raise ValueError('Image does not contain a full message or message header corrupted.')

    # convert bits to bytes
    data = bytearray()
    for i in range(0, len(message_bits), 8):
        byte = _bits_to_int(message_bits[i:i+8])
        data.append(byte)
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('Failed to decode hidden bytes as UTF-8. Data may be corrupted or not text.')

# --- GUI Application ---

class StegoApp:
    def __init__(self, root):
        self.root = root
        root.title('Aplikasi Steganografi Teks (LSB)')

        # state
        self.orig_image = None
        self.stego_image = None
        self.orig_tk = None
        self.stego_tk = None
        self.orig_path = None

        # layout
        top_frame = tk.Frame(root)
        top_frame.pack(fill='x', padx=8, pady=8)

        btn_load = tk.Button(top_frame, text='Load Image', command=self.load_image)
        btn_load.pack(side='left')

        btn_save = tk.Button(top_frame, text='Save Stego Image', command=self.save_stego)
        btn_save.pack(side='left', padx=6)

        btn_extract = tk.Button(top_frame, text='Extract Text', command=self.extract_text)
        btn_extract.pack(side='left', padx=6)

        middle = tk.Frame(root)
        middle.pack(fill='both', expand=True, padx=8)

        # Image panels
        img_frame = tk.Frame(middle)
        img_frame.pack(side='left', fill='both', expand=True)

        lbl1 = tk.Label(img_frame, text='Citra Awal')
        lbl1.pack()
        self.canvas_orig = tk.Label(img_frame, bd=2, relief='sunken')
        self.canvas_orig.pack(padx=4, pady=4)

        lbl2 = tk.Label(img_frame, text='Citra Hasil Stego')
        lbl2.pack()
        self.canvas_stego = tk.Label(img_frame, bd=2, relief='sunken')
        self.canvas_stego.pack(padx=4, pady=4)

        # Right side: text entry and controls
        ctrl_frame = tk.Frame(middle)
        ctrl_frame.pack(side='right', fill='y')

        tk.Label(ctrl_frame, text='Masukkan teks yang ingin di-segano:').pack(anchor='w')
        self.txt_entry = scrolledtext.ScrolledText(ctrl_frame, width=40, height=10)
        self.txt_entry.pack(pady=6)

        btn_embed = tk.Button(ctrl_frame, text='Embed Text →', command=self.embed_text)
        btn_embed.pack(fill='x')

        tk.Label(ctrl_frame, text='Hasil ekstraksi:').pack(anchor='w', pady=(12,0))
        self.txt_extracted = scrolledtext.ScrolledText(ctrl_frame, width=40, height=10)
        self.txt_extracted.pack(pady=6)

        # status
        self.status = tk.Label(root, text='Ready', anchor='w')
        self.status.pack(fill='x')

    def set_status(self, s):
        self.status.config(text=s)
        self.root.update_idletasks()

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[('Image files', '*.png;*.jpg;*.jpeg;*.bmp'), ('All files', '*.*')])
        if not path:
            return
        try:
            img = Image.open(path).convert('RGBA') if img_has_alpha(path:=path) else Image.open(path).convert('RGB')
            self.orig_image = img
            self.orig_path = path
            self.stego_image = None
            self.display_images()
            self.set_status(f'Loaded image: {os.path.basename(path)} — size {img.size[0]}x{img.size[1]}')
        except Exception as e:
            messagebox.showerror('Error', f'Gagal membuka gambar: {e}')

    def display_images(self):
        # helper to resize for display while keeping aspect ratio
        def prepare_tk(img, maxsize=(400,300)):
            if img is None:
                return None
            w, h = img.size
            mw, mh = maxsize
            scale = min(mw/w, mh/h, 1)
            size = (int(w*scale), int(h*scale))
            img_resized = img.resize(size, Image.LANCZOS)
            return ImageTk.PhotoImage(img_resized)

        self.orig_tk = prepare_tk(self.orig_image)
        self.stego_tk = prepare_tk(self.stego_image)

        self.canvas_orig.config(image=self.orig_tk)
        self.canvas_stego.config(image=self.stego_tk)

    def embed_text(self):
        if self.orig_image is None:
            messagebox.showwarning('Peringatan', 'Silakan load citra terlebih dahulu.')
            return
        text = self.txt_entry.get('1.0', 'end').rstrip('\n')
        if not text:
            messagebox.showwarning('Peringatan', 'Masukkan teks yang ingin di-embed.')
            return
        try:
            # work on RGB/RGBA copy
            img = self.orig_image.convert('RGBA') if self.orig_image.mode == 'RGBA' else self.orig_image.convert('RGB')
            stego = embed_text_in_image(img, text)
            # preserve mode
            if self.orig_image.mode == 'RGBA':
                stego = stego.convert('RGBA')
            else:
                stego = stego.convert('RGB')
            self.stego_image = stego
            self.display_images()
            self.set_status('Teks berhasil di-embed ke citra (lihat Citra Hasil Stego).')
        except Exception as e:
            messagebox.showerror('Error', f'Gagal embed: {e}')

    def extract_text(self):
        if self.stego_image is None and self.orig_image is None:
            messagebox.showwarning('Peringatan', 'Silakan load citra atau citra stego terlebih dahulu.')
            return
        # prefer stego image if present, else try from loaded image
        img = self.stego_image if self.stego_image is not None else self.orig_image
        try:
            text = extract_text_from_image(img)
            self.txt_extracted.delete('1.0', 'end')
            self.txt_extracted.insert('1.0', text)
            self.set_status('Teks berhasil diekstrak dari citra.')
        except Exception as e:
            messagebox.showerror('Error', f'Gagal ekstrak teks: {e}')

    def save_stego(self):
        if self.stego_image is None:
            messagebox.showwarning('Peringatan', 'Belum ada citra stego untuk disimpan. Silakan embed teks terlebih dahulu.')
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG image','*.png'), ('JPEG image','*.jpg;*.jpeg')])
        if not path:
            return
        try:
            # always save as PNG to avoid lossy compression issues when storing LSB
            self.stego_image.save(path, format='PNG')
            self.set_status(f'Stego image saved: {os.path.basename(path)}')
        except Exception as e:
            messagebox.showerror('Error', f'Gagal simpan: {e}')

# small helper to detect alpha by file extension (best-effort)
def img_has_alpha(path):
    ext = os.path.splitext(path)[1].lower()
    return ext in ['.png', '.tiff']


if __name__ == '__main__':
    root = tk.Tk()
    app = StegoApp(root)
    root.geometry('1000x600')
    root.mainloop()
