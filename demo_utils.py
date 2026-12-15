"""
demo_utils.py - fungsi bantu untuk demo Streamlit.

Isi:
- simulasi oklusi yang IDENTIK dengan pembuatan split_oklusi di penelitian
  (to_tensor -> RandomErasing luas 2-20%, rasio 0.3-3.3, isi noise acak -> to_pil_image -> JPEG kualitas 75)
- baca gambar upload (termasuk koreksi rotasi EXIF foto HP)
- gambar kotak wajah di foto asli
"""
import io

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageOps

# Parameter sama persis dengan notebook Training_Evaluasi_Model_Local_v20 (bagian 3)
OKLUSI_JPEG_QUALITY = 75
OKLUSI_ERASER = T.RandomErasing(p=1.0, scale=(0.02, 0.20), ratio=(0.3, 3.3), value="random")


def load_image(data: bytes) -> Image.Image:
    """Bytes file upload -> PIL RGB. Rotasi EXIF (foto dari HP) dikoreksi dulu supaya wajah tegak."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def occlusion_tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Sama dengan to_pil_image() di Colab/Linux tempat split_oklusi dibuat: nilai x255 dipotong ke bilangan
    bulat lalu "terbungkus" modulo 256, sehingga noise menjadi noise warna-warni penuh."""
    arr = tensor.mul(255).to(torch.int64).remainder(256).to(torch.uint8)
    return Image.fromarray(arr.permute(1, 2, 0).numpy())


def jpeg_ulang(img: Image.Image, quality: int = OKLUSI_JPEG_QUALITY) -> Image.Image:
    """Simpan-muat JPEG di memori (kompresi ulang seperti file split_oklusi)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def occlude_like_preprocessing(img: Image.Image, seed: int, apply_patch: bool = True,
                               apply_jpeg: bool = True) -> Image.Image:
    """Tiru pembuatan gambar split_oklusi. Seed membuat posisi & isi tambalan bisa diulang (seed sama -> tambalan
    sama), tanpa mengganggu generator acak global aplikasi."""
    if apply_patch:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            img = occlusion_tensor_to_pil(OKLUSI_ERASER(T.functional.to_tensor(img)))
    if apply_jpeg:
        img = jpeg_ulang(img)
    return img


def variasi_oklusi(face: Image.Image, seed: int) -> dict:
    """Empat versi wajah untuk analisis dekomposisi seperti bagian 11.2 notebook.
    Key: (nama tampilan, kondisi threshold yang dipakai)."""
    return {
        "asli": face,
        "jpeg75_saja": occlude_like_preprocessing(face, seed, apply_patch=False, apply_jpeg=True),
        "tambalan_saja": occlude_like_preprocessing(face, seed, apply_patch=True, apply_jpeg=False),
        "oklusi_penuh": occlude_like_preprocessing(face, seed, apply_patch=True, apply_jpeg=True),
    }


def gambar_kotak(img: Image.Image, box, label: str = "", warna: str = "#2ecc71") -> Image.Image:
    """Salinan foto dengan kotak wajah [x1, y1, x2, y2] (sudah termasuk margin 20%) dan label kecil."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    tebal = max(2, round(min(out.size) / 150))
    draw.rectangle(box, outline=warna, width=tebal)
    if label:
        x1, y1 = box[0], box[1]
        tinggi_teks = 11 + tebal * 2
        ty = y1 - tinggi_teks if y1 >= tinggi_teks else y1
        lebar = int(draw.textlength(label)) + 8
        draw.rectangle([x1, ty, x1 + lebar, ty + tinggi_teks], fill=warna)
        draw.text((x1 + 4, ty + 2), label, fill="white")
    return out
