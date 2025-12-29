#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplikasi Steganografi Teks (LSB) dengan PyQt5 + OpenCV
Versi: v1.1 (perubahan: pratinjau gambar kini *hanya mengecil*, tidak membesar/zoom)
-----------------------------------------------------------------------
Fitur:
- Muat citra asal (PNG/JPG, disarankan PNG).
- Sisipkan teks (UTF-8) ke dalam citra menggunakan 1 bit LSB per kanal (B,G,R).
- Simpan citra hasil stegano (disarankan format lossless seperti PNG).
- Muat citra stegano dan ekstrak teks kembali.
- Pratinjau citra asal & citra stegano dan tampilkan kapasitas maksimum.
- Validasi kapasitas & penghitung karakter real-time.
Catatan:
- JPEG menggunakan kompresi lossy yang dapat merusak LSB. Gunakan PNG atau format lossless lain saat menyimpan.
- Pratinjau tidak lagi melakukan upscaling (membesar). Jika gambar lebih kecil dari area panel,
  ia ditampilkan pada ukuran aslinya agar tidak terlihat "nge-zoom".
"""
import sys
import os
from typing import Optional

import cv2
import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QTextEdit, QPushButton,
    QFileDialog, QHBoxLayout, QVBoxLayout, QGridLayout, QMessageBox, QStatusBar
)
from PyQt5.QtGui import QPixmap, QImage, QFont


# =========================
# Utilitas Steganografi LSB
# =========================

HEADER_NUM_BYTES = 4  # 32-bit panjang pesan (dalam byte), big-endian


def _bytes_to_bits(arr: bytes) -> np.ndarray:
    """Konversi bytes -> bit (np.uint8 berisi {0,1})."""
    if not arr:
        return np.array([], dtype=np.uint8)
    data = np.frombuffer(arr, dtype=np.uint8)
    return np.unpackbits(data)


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    """Konversi bit (np.uint8 berisi {0,1}) -> bytes. Panjang bits harus kelipatan 8."""
    if bits.size == 0:
        return b""
    # Pastikan panjang kelipatan 8
    if bits.size % 8 != 0:
        # Pad dengan nol ke kanan jika perlu (harusnya tidak terjadi pada alur normal)
        pad = 8 - (bits.size % 8)
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    packed = np.packbits(bits)
    return packed.tobytes()


def compute_capacity_bytes(img_bgr: np.ndarray) -> int:
    """Kapasitas maksimum payload (dalam byte) yang dapat disisipkan pada citra.
    Menggunakan 1 bit per kanal (B,G,R), dikurangi header 32-bit.
    """
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        return 0
    h, w, c = img_bgr.shape
    total_bits = h * w * c  # 1 bit per kanal
    header_bits = HEADER_NUM_BYTES * 8  # 32
    if total_bits <= header_bits:
        return 0
    payload_bits = total_bits - header_bits
    return payload_bits // 8


def embed_text_lsb(img_bgr: np.ndarray, text: str) -> np.ndarray:
    """Sisipkan teks UTF-8 ke dalam citra BGR (OpenCV) menggunakan LSB.
    Mengembalikan citra BGR hasil.
    """
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Citra tidak valid. Pastikan citra berformat warna BGR 3-kanal.")

    data = text.encode("utf-8")
    length = len(data)

    # Buat header 4 byte (big-endian) berisi panjang payload dalam byte
    header = length.to_bytes(HEADER_NUM_BYTES, byteorder="big", signed=False)
    payload = header + data

    bits = _bytes_to_bits(payload)  # np.uint8 berisi 0/1
    flat = img_bgr.reshape(-1).copy()

    if bits.size > flat.size:
        raise ValueError("Payload melebihi kapasitas citra. Gunakan citra berukuran lebih besar atau kurangi panjang teks.")

    # Tulis hanya pada bagian depan sejumlah bits
    flat[:bits.size] = (flat[:bits.size] & 0xFE) | bits
    out = flat.reshape(img_bgr.shape).copy()
    return out


def extract_text_lsb(img_bgr: np.ndarray) -> str:
    """Ekstrak teks UTF-8 dari citra BGR (OpenCV) menggunakan protokol header 32-bit."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Citra tidak valid. Pastikan citra berformat warna BGR 3-kanal.")

    flat = img_bgr.reshape(-1)
    lsb = (flat & 1).astype(np.uint8)

    header_bits = lsb[: HEADER_NUM_BYTES * 8]
    header_bytes = _bits_to_bytes(header_bits)
    if len(header_bytes) != HEADER_NUM_BYTES:
        raise ValueError("Header tidak lengkap. Citra bukan citra stegano yang valid.")

    payload_len = int.from_bytes(header_bytes, byteorder="big", signed=False)
    needed_bits = payload_len * 8

    total_available_bits = lsb.size - (HEADER_NUM_BYTES * 8)
    if needed_bits > total_available_bits:
        raise ValueError("Panjang payload pada header melebihi kapasitas citra. File kemungkinan rusak atau bukan citra stegano valid.")

    data_bits = lsb[HEADER_NUM_BYTES * 8 : HEADER_NUM_BYTES * 8 + needed_bits]
    data_bytes = _bits_to_bytes(data_bits)
    # Decode aman: jika ada byte invalid, diganti karakter pengganti
    return data_bytes.decode("utf-8", errors="replace")


# =======================
# Utilitas Tampilan (Qt)
# =======================

def cv_to_qpixmap(img_bgr: Optional[np.ndarray]) -> QPixmap:
    """Konversi citra OpenCV (BGR/GRAYSCALE) ke QPixmap (RGB)."""
    if img_bgr is None:
        return QPixmap()
    if img_bgr.ndim == 2:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    bytes_per_line = 3 * w
    qimg = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())  # copy() agar memory aman


class ImageLabel(QLabel):
    """QLabel yang otomatis menskalakan pixmap sambil mempertahankan rasio.
       Perubahan v1.1: hanya *downscale* (tidak membesar)."""
    def __init__(self, text=""):
        super().__init__(text)
        self._pixmap = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("QLabel { background: #222; color: #ddd; border: 1px solid #444; }")

    def setPixmap(self, pm: QPixmap):
        self._pixmap = pm
        super().setPixmap(self._scaled())

    def resizeEvent(self, event):
        if not self._pixmap.isNull():
            super().setPixmap(self._scaled())
        super().resizeEvent(event)

    def _scaled(self) -> QPixmap:
        if self._pixmap.isNull():
            return QPixmap()
        # Jangan melakukan upscaling: jika pixmap lebih kecil dari area label, tampilkan ukuran aslinya.
        if self._pixmap.width() <= self.width() and self._pixmap.height() <= self.height():
            return self._pixmap
        # Jika lebih besar, kecilkan agar muat dengan mempertahankan rasio aspek.
        return self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)


# =====================
# Aplikasi Utama (GUI)
# =====================

class SteganoApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Steganografi Teks - PyQt5 + OpenCV (LSB)")
        self.resize(1200, 760)

        # Data citra
        self.img_src: Optional[np.ndarray] = None
        self.img_stego: Optional[np.ndarray] = None
        self.src_path: Optional[str] = None
        self.stego_path: Optional[str] = None

        # Komponen UI
        self._build_ui()
        self._connect_signals()
        self._update_capacity_ui()

    # ---- UI Builder ----
    def _build_ui(self):
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Bar tombol
        self.btn_open_src = QPushButton("Buka Citra Asal…")
        self.btn_open_stego = QPushButton("Muat Citra Stegano…")
        self.btn_save_stego = QPushButton("Simpan Citra Stegano…")
        self.btn_embed = QPushButton("Sisipkan Teks →")
        self.btn_extract = QPushButton("Ekstrak Teks ←")
        self.btn_copy = QPushButton("Salin Teks Hasil")
        self.btn_clear = QPushButton("Bersihkan")

        for b in (self.btn_embed, self.btn_extract):
            b.setCursor(Qt.PointingHandCursor)

        top_row = QHBoxLayout()
        top_row.addWidget(self.btn_open_src)
        top_row.addWidget(self.btn_open_stego)
        top_row.addWidget(self.btn_save_stego)
        top_row.addStretch(1)
        top_row.addWidget(self.btn_embed)
        top_row.addWidget(self.btn_extract)
        top_row.addWidget(self.btn_copy)
        top_row.addWidget(self.btn_clear)
        layout.addLayout(top_row)

        # Area pratinjau citra
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        self.lbl_src = ImageLabel("Citra Asal")
        self.lbl_stego = ImageLabel("Citra Stegano")

        title_font = QFont()
        title_font.setPointSize(10)
        title_font.setBold(True)

        self.title_src = QLabel("Citra Asal")
        self.title_src.setFont(title_font)
        self.title_stego = QLabel("Citra Stegano")
        self.title_stego.setFont(title_font)

        self.meta_src = QLabel("—")
        self.meta_stego = QLabel("—")
        for m in (self.meta_src, self.meta_stego):
            m.setStyleSheet("color:#666")

        grid.addWidget(self.title_src, 0, 0)
        grid.addWidget(self.title_stego, 0, 1)
        grid.addWidget(self.lbl_src, 1, 0)
        grid.addWidget(self.lbl_stego, 1, 1)
        grid.addWidget(self.meta_src, 2, 0)
        grid.addWidget(self.meta_stego, 2, 1)

        layout.addLayout(grid, stretch=1)

        # Area teks
        text_grid = QGridLayout()
        text_grid.setHorizontalSpacing(12)
        text_grid.setVerticalSpacing(6)

        self.title_in = QLabel("Teks untuk disisipkan (UTF-8)")
        self.title_in.setFont(title_font)
        self.title_out = QLabel("Teks hasil ekstraksi")
        self.title_out.setFont(title_font)

        self.txt_in = QTextEdit()
        self.txt_out = QTextEdit()
        self.txt_out.setReadOnly(True)

        # Placeholder
        self.txt_in.setPlaceholderText("Ketik atau tempel teks yang ingin disisipkan…")
        self.txt_out.setPlaceholderText("Hasil ekstraksi akan muncul di sini…")

        # Meta & hitung
        self.counter_in = QLabel("0 karakter")
        self.counter_out = QLabel("0 karakter")
        self.capacity_label = QLabel("Kapasitas: —")
        self.capacity_label.setStyleSheet("color:#666")

        text_grid.addWidget(self.title_in, 0, 0)
        text_grid.addWidget(self.title_out, 0, 1)
        text_grid.addWidget(self.txt_in, 1, 0)
        text_grid.addWidget(self.txt_out, 1, 1)

        meta_row = QHBoxLayout()
        meta_row.addWidget(self.counter_in)
        meta_row.addStretch(1)
        meta_row.addWidget(self.capacity_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.counter_out)

        layout.addLayout(text_grid, stretch=1)
        layout.addLayout(meta_row)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)

    def _connect_signals(self):
        self.btn_open_src.clicked.connect(self._on_open_src)
        self.btn_open_stego.clicked.connect(self._on_open_stego)
        self.btn_save_stego.clicked.connect(self._on_save_stego)
        self.btn_embed.clicked.connect(self._on_embed)
        self.btn_extract.clicked.connect(self._on_extract)
        self.btn_copy.clicked.connect(self._on_copy_out)
        self.btn_clear.clicked.connect(self._on_clear_all)
        self.txt_in.textChanged.connect(self._update_counters)

    # ---- Helpers ----
    def _update_counters(self):
        text = self.txt_in.toPlainText()
        self.counter_in.setText(f"{len(text)} karakter")
        self._update_capacity_ui()
        self.counter_out.setText(f"{len(self.txt_out.toPlainText())} karakter")

    def _update_capacity_ui(self):
        if self.img_src is not None:
            cap = compute_capacity_bytes(self.img_src)
            h, w, c = self.img_src.shape
            self.capacity_label.setText(
                f"Kapasitas maksimum: {cap} byte (~{cap} karakter ASCII) "
                f"pada citra {w}×{h}×{c}"
            )
            self.meta_src.setText(f"Ukuran: {w}×{h} px, Kanal: {c}, Path: {self.src_path or '—'}")
        else:
            self.capacity_label.setText("Kapasitas: — (muat citra asal untuk menghitung)")
            self.meta_src.setText("—")

        if self.img_stego is not None:
            h2, w2, c2 = self.img_stego.shape
            self.meta_stego.setText(f"Ukuran: {w2}×{h2} px, Kanal: {c2}, Path: {self.stego_path or '—'}")
        else:
            self.meta_stego.setText("—")

    def _load_image(self, path: str) -> Optional[np.ndarray]:
        if not path or not os.path.exists(path):
            return None
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # paksa 3 kanal BGR
        return img

    def _choose_open_file(self, caption: str) -> Optional[str]:
        path, _ = QFileDialog.getOpenFileName(self, caption, "", "Images (*.png *.jpg *.jpeg *.bmp)")
        return path or None

    def _choose_save_file(self, caption: str, default_name: str = "stegano.png") -> Optional[str]:
        path, _ = QFileDialog.getSaveFileName(self, caption, default_name, "PNG Image (*.png);;BMP Image (*.bmp);;All Files (*)")
        return path or None

    def _show_error(self, title: str, message: str):
        QMessageBox.critical(self, title, message)

    def _show_info(self, title: str, message: str):
        QMessageBox.information(self, title, message)

    # ---- Slots ----
    def _on_open_src(self):
        path = self._choose_open_file("Pilih Citra Asal")
        if not path:
            return
        img = self._load_image(path)
        if img is None:
            self._show_error("Gagal", "Tidak dapat membuka citra.")
            return
        self.img_src = img
        self.src_path = path
        self.lbl_src.setPixmap(cv_to_qpixmap(self.img_src))
        self.status.showMessage(f"Citra asal dimuat: {path}", 5000)
        self._update_capacity_ui()

    def _on_open_stego(self):
        path = self._choose_open_file("Pilih Citra Stegano")
        if not path:
            return
        img = self._load_image(path)
        if img is None:
            self._show_error("Gagal", "Tidak dapat membuka citra.")
            return
        self.img_stego = img
        self.stego_path = path
        self.lbl_stego.setPixmap(cv_to_qpixmap(self.img_stego))
        self.status.showMessage(f"Citra stegano dimuat: {path}", 5000)
        self._update_capacity_ui()

    def _on_save_stego(self):
        if self.img_stego is None:
            self._show_error("Tidak ada citra", "Belum ada citra stegano untuk disimpan.")
            return
        path = self._choose_save_file("Simpan Citra Stegano")
        if not path:
            return
        # Peringatkan jika bukan PNG/BMP
        ext = os.path.splitext(path)[1].lower()
        if ext not in [".png", ".bmp"]:
            reply = QMessageBox.warning(
                self,
                "Format tidak disarankan",
                "Anda memilih format yang berpotensi merusak LSB (mis. JPG). "
                "Lanjutkan menyimpan? (Disarankan gunakan PNG/BMP)",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
        ok = cv2.imwrite(path, self.img_stego)
        if ok:
            self.status.showMessage(f"Citra stegano disimpan ke {path}", 5000)
            self._show_info("Tersimpan", f"Berhasil menyimpan citra stegano ke:\n{path}")
        else:
            self._show_error("Gagal", "Gagal menyimpan citra stegano.")

    def _on_embed(self):
        if self.img_src is None:
            self._show_error("Citra belum dimuat", "Silakan muat citra asal terlebih dahulu.")
            return
        text = self.txt_in.toPlainText()
        if not text:
            self._show_error("Teks kosong", "Masukkan teks yang ingin disisipkan.")
            return

        # Validasi kapasitas
        cap = compute_capacity_bytes(self.img_src)
        need = len(text.encode("utf-8"))
        if need > cap:
            self._show_error(
                "Kapasitas tidak cukup",
                f"Teks membutuhkan {need} byte, sementara kapasitas citra {cap} byte.\n"
                "Gunakan citra lebih besar atau perpendek teks."
            )
            return

        try:
            stego = embed_text_lsb(self.img_src, text)
        except Exception as e:
            self._show_error("Gagal menyisipkan", str(e))
            return

        self.img_stego = stego
        self.stego_path = None
        self.lbl_stego.setPixmap(cv_to_qpixmap(self.img_stego))
        self.status.showMessage("Teks berhasil disisipkan ke citra (belum disimpan).", 5000)
        self._update_capacity_ui()

    def _on_extract(self):
        # Ekstraksi dari citra stegano bila ada, jika tidak dari citra di kanan yang dimuat
        if self.img_stego is None and self.img_src is not None:
            # Izinkan pengguna mengekstrak juga dari citra asal (kalau-kalau yang dimuat memang stego)
            candidate = self.img_src
        elif self.img_stego is not None:
            candidate = self.img_stego
        else:
            self._show_error("Tidak ada citra", "Muat citra stegano atau citra asal terlebih dahulu.")
            return

        try:
            text = extract_text_lsb(candidate)
        except Exception as e:
            self._show_error("Gagal mengekstrak", str(e))
            return

        self.txt_out.setPlainText(text)
        self.counter_out.setText(f"{len(text)} karakter")
        self.status.showMessage("Ekstraksi teks selesai.", 5000)

    def _on_copy_out(self):
        text = self.txt_out.toPlainText()
        if not text:
            self._show_info("Kosong", "Belum ada teks hasil ekstraksi.")
            return
        QApplication.clipboard().setText(text)
        self.status.showMessage("Teks hasil disalin ke clipboard.", 3000)

    def _on_clear_all(self):
        self.img_src = None
        self.img_stego = None
        self.src_path = None
        self.stego_path = None
        self.lbl_src.setPixmap(QPixmap())
        self.lbl_stego.setPixmap(QPixmap())
        self.txt_in.clear()
        self.txt_out.clear()
        self._update_capacity_ui()
        self.status.showMessage("Semua bidang dibersihkan.", 3000)


def main():
    app = QApplication(sys.argv)
    # Ikon & gaya sederhana
    app.setApplicationName("Steganografi Teks (PyQt5 + OpenCV)")
    w = SteganoApp()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
