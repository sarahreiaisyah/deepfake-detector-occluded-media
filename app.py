"""
app.py - Demo web Deteksi DeepFake (Swin Transformer + XceptionNet + Ensemble) dengan Streamlit.

Tugas Akhir: "Evaluasi Ketahanan Deteksi DeepFake Berbasis Transformer terhadap Oklusi Wajah"

Jalankan:
    streamlit run app.py

Sumber model (dicek berurutan):
  1. folder lokal: variabel DEEPFAKE_MODEL_DIR, atau ./model  (isi folder export/v20 hasil notebook)
  2. Hugging Face Hub: secret/variabel HF_MODEL_REPO (mis. "namakamu/deepfake-v20"), + HF_TOKEN kalau repo privat.
     Dipakai saat deploy di Streamlit Community Cloud (file .pth terlalu besar untuk GitHub).
Pengaturan opsional: BATCH_SIZE (default 4, hemat memori; hasil prediksi tidak berubah), MAX_FRAMES (default 16).
Semua langkah inferensi (crop wajah, TTA, rata-rata seed, ensemble, threshold per kondisi) dikerjakan oleh
deepfake_detector.py yang SAMA dengan hasil ekspor notebook, jadi hasilnya konsisten dengan evaluasi.
"""
import functools
import os
import tempfile
import threading

import pandas as pd
import streamlit as st
import torch

import demo_utils as du
from deepfake_detector import DeepfakeDetector

APP_DIR = os.path.dirname(os.path.abspath(__file__))
URUTAN_MODEL = ["ensemble", "swin", "xception"]
NAMA_PENDEK = {"ensemble": "Ensemble", "swin": "Swin Transformer", "xception": "XceptionNet"}
NAMA_KONDISI = {"bersih": "Bersih (wajah terlihat penuh)", "oklusi": "Oklusi (wajah tertutup sebagian)"}
NAMA_VARIASI = {
    "asli": ("Wajah asli", "bersih"),
    "jpeg75_saja": ("JPEG 75 saja", "oklusi"),
    "tambalan_saja": ("Tambalan saja", "oklusi"),
    "oklusi_penuh": ("Oklusi penuh", "oklusi"),
}
TIPE_FOTO = ["jpg", "jpeg", "png", "webp", "bmp"]
TIPE_VIDEO = ["mp4", "avi", "mov", "mkv", "webm"]

st.set_page_config(page_title="Deteksi DeepFake", page_icon="🕵️", layout="wide")


# ============================================================================ pengaturan & model
def pengaturan(nama: str, default=None):
    """Baca pengaturan dari variabel lingkungan, lalu dari Secrets Streamlit (Community Cloud / .streamlit/secrets.toml)."""
    nilai = os.environ.get(nama)
    if nilai:
        return nilai
    try:
        return st.secrets.get(nama, default)
    except Exception:  # noqa: BLE001 - belum ada secrets.toml
        return default


MODEL_DIR_LOKAL = pengaturan("DEEPFAKE_MODEL_DIR") or os.path.join(APP_DIR, "model")
HF_MODEL_REPO = pengaturan("HF_MODEL_REPO")
BATCH_SIZE = int(pengaturan("BATCH_SIZE", 4))
MAX_FRAMES = max(4, int(pengaturan("MAX_FRAMES", 16)))


@st.cache_resource(show_spinner="Mengunduh model dari Hugging Face Hub (hanya saat server baru menyala, ±1–3 menit)...")
def unduh_model_hf(repo: str, token) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, repo_type="model", token=token or None,
                             local_dir=os.path.join(APP_DIR, "model_hf"),
                             allow_patterns=["*.json", "*.pth", "*.tflite"])


@st.cache_resource(show_spinner="Memuat model Swin Transformer & XceptionNet (hanya sekali)...")
def muat_detector(model_dir: str, batch_size: int) -> DeepfakeDetector:
    det = DeepfakeDetector(model_dir)
    # Batch kecil = memori puncak lebih rendah (penting di server gratis ±2,7 GB). Tiap wajah tetap dihitung
    # sendiri-sendiri, jadi hasil prediksi identik dengan batch berapa pun.
    det.predict_faces = functools.partial(DeepfakeDetector.predict_faces, det, batch_size=batch_size)
    return det


@st.cache_resource
def kunci_inferensi() -> threading.Lock:
    """Satu kunci untuk semua pengunjung: inferensi dijalankan bergantian supaya memori GPU/CPU aman
    walau link demo dibuka beberapa orang sekaligus."""
    return threading.Lock()


if os.path.isfile(os.path.join(MODEL_DIR_LOKAL, "detector_config.json")):
    MODEL_DIR = MODEL_DIR_LOKAL
elif HF_MODEL_REPO:
    try:
        MODEL_DIR = unduh_model_hf(HF_MODEL_REPO, pengaturan("HF_TOKEN"))
    except Exception as e:  # noqa: BLE001
        st.error(f"Model gagal diunduh dari Hugging Face Hub (`{HF_MODEL_REPO}`): {e}")
        st.markdown("Cek nama repo di Secrets (`HF_MODEL_REPO`), dan kalau repo privat, isi `HF_TOKEN` dengan "
                    "token *read* yang benar. Lihat README.md bagian Deploy.")
        st.stop()
    if not os.path.isfile(os.path.join(MODEL_DIR, "detector_config.json")):
        st.error(f"Repo `{HF_MODEL_REPO}` tidak berisi `detector_config.json`. Upload isi folder export/v20 ke repo itu.")
        st.stop()
else:
    st.error("Folder model belum disiapkan.")
    st.markdown(
        f"Folder yang dicari: `{MODEL_DIR_LOKAL}`\n\n"
        "Salin **isi** folder `faceforensics++/export/v20` (hasil notebook) ke folder `model/` di samping "
        "`app.py`, atau set variabel lingkungan `DEEPFAKE_MODEL_DIR` ke folder tersebut. Untuk deploy online, isi "
        "`HF_MODEL_REPO` di Secrets. Lihat README.md.")
    st.stop()

try:
    det = muat_detector(MODEL_DIR, BATCH_SIZE)
except Exception as e:  # noqa: BLE001 - tampilkan pesan yang jelas di halaman
    st.error(f"Model gagal dimuat: {e}")
    st.stop()
CFG = det.config
LOCK = kunci_inferensi()


def jalankan(fungsi, *args, tta=True, **kwargs):
    """Jalankan satu langkah inferensi secara bergantian, dengan TTA aktif/nonaktif sesuai pilihan."""
    with LOCK:
        det.tta_views = CFG["tta"]["views"] if tta else ["asli"]
        return fungsi(*args, **kwargs)


# ============================================================================ analisis (di-cache)
# Streamlit menjalankan ulang seluruh skrip setiap ada klik. Hasil di-cache per (file, kondisi, TTA) supaya
# model tidak menghitung ulang gambar yang sama.
@st.cache_data(max_entries=32, show_spinner=False)
def analisis_foto(kunci: str, kondisi: str, tta: bool, sudah_crop: bool, _data: bytes) -> dict:
    img = du.load_image(_data)
    if sudah_crop:
        hasil = jalankan(det.predict_face, img, kondisi, tta=tta)
        hasil.update(wajah_terdeteksi=True, wajah=img, sudah_crop=True)
        return hasil
    hasil = jalankan(det.predict_image, img, kondisi, tta=tta)
    if hasil.get("wajah_terdeteksi"):
        hasil["foto_kotak"] = du.gambar_kotak(img, hasil["kotak_wajah"], f"wajah {hasil['skor_deteksi']:.2f}")
    return hasil


@st.cache_data(max_entries=8, show_spinner=False)
def analisis_video(kunci: str, nama: str, kondisi: str, tta: bool, n_frames: int, _data: bytes) -> dict:
    akhiran = os.path.splitext(nama)[1] or ".mp4"
    fd, path = tempfile.mkstemp(suffix=akhiran)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_data)
        return jalankan(det.predict_video, path, n_frames=n_frames, condition=kondisi, tta=tta)
    finally:
        os.remove(path)                       # video tidak disimpan setelah dianalisis


@st.cache_data(max_entries=32, show_spinner=False)
def crop_wajah(kunci: str, sudah_crop: bool, _data: bytes):
    img = du.load_image(_data)
    if sudah_crop:
        return img, {"wajah_terdeteksi": True}
    return jalankan(det.cropper.crop, img)


@st.cache_data(max_entries=32, show_spinner=False)
def analisis_oklusi(kunci: str, seed: int, tta: bool, _face) -> dict:
    var = du.variasi_oklusi(_face, seed)
    hasil = {"asli": jalankan(det.predict_face, var["asli"], "bersih", tta=tta)}
    lain = [k for k in var if k != "asli"]
    for k, r in zip(lain, jalankan(det.predict_faces, [var[k] for k in lain], "oklusi", tta=tta)):
        hasil[k] = r
    return {"gambar": var, "hasil": hasil}


def kunci_file(f) -> str:
    """Identitas file upload tanpa meng-hash isinya (cepat untuk video besar)."""
    return f"{getattr(f, 'file_id', '')}|{f.name}|{f.size}"


# ============================================================================ tampilan hasil
def kartu_label(hasil: dict, judul: str = ""):
    p, t = hasil["prob_fake"], hasil["threshold"]
    teks = (f"Probabilitas fake (ensemble): **{p:.1%}** · threshold {t:.2f} · "
            f"kondisi *{hasil['kondisi']}*")
    if judul:
        teks = f"{judul}  \n{teks}"
    if hasil["label"] == "FAKE":
        st.error(f"### 🚨 FAKE (DeepFake)\n{teks}")
    else:
        st.success(f"### ✅ REAL (Asli)\n{teks}")


def tabel_model(hasil: dict):
    baris = [{"Model": NAMA_PENDEK[k], "Prob. fake": hasil["model"][k]["prob_fake"],
              "Threshold": hasil["model"][k]["threshold"], "Prediksi": hasil["model"][k]["label"]}
             for k in URUTAN_MODEL]
    st.dataframe(
        pd.DataFrame(baris), hide_index=True,
        column_config={
            "Prob. fake": st.column_config.ProgressColumn("Prob. fake", min_value=0.0, max_value=1.0, format="%.3f",
                                                          width="medium"),
            "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f", width="small"),
            "Prediksi": st.column_config.TextColumn("Prediksi", width="small"),
        })
    st.caption("Label = FAKE jika probabilitas fake ≥ threshold. Threshold & bobot ensemble dikalibrasi di "
               "data validasi, terpisah untuk kondisi bersih dan oklusi.")


# ============================================================================ sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    kondisi = st.radio("Kondisi wajah pada input", list(NAMA_KONDISI), format_func=NAMA_KONDISI.get,
                       help="Memilih threshold & bobot ensemble hasil kalibrasi untuk kondisi tersebut. "
                            "Pilih 'Oklusi' kalau wajah tertutup sebagian (masker, tangan, objek, dsb.).")
    tta = st.toggle("Test-Time Augmentation (4 view)", value=bool(CFG["tta"]["aktif"]),
                    help="Sesuai penelitian: rata-rata dari gambar asli, flip, zoom 1.1x, dan zoom+flip. "
                         "Matikan kalau berjalan di CPU dan terasa lambat (4x lebih cepat, hasil sedikit berbeda).")
    st.divider()
    perangkat = torch.cuda.get_device_name(0) if det.device.type == "cuda" else "CPU"
    n_bobot = sum(len(v) for v in det.models.values())
    st.caption(f"**Model:** run {CFG.get('run_tag', '-')} · seed {CFG.get('seeds', '-')} · {n_bobot} bobot  \n"
               f"**Perangkat:** {perangkat}")
    st.caption("Foto/video yang di-upload hanya diproses di memori dan tidak disimpan.")

# ============================================================================ halaman
st.title("🕵️ Deteksi DeepFake pada Wajah")
st.markdown("**Swin Transformer** (model utama) · **XceptionNet** (baseline) · **Ensemble** keduanya — "
            "dilatih pada FaceForensics++ (c23), dievaluasi pada wajah bersih dan wajah teroklusi.")

tab_foto, tab_video, tab_oklusi, tab_info = st.tabs(
    ["📷 Foto", "🎞️ Video", "🧪 Simulasi Oklusi", "ℹ️ Tentang Model"])

# ---------------------------------------------------------------------------- foto
with tab_foto:
    kiri, kanan = st.columns([5, 6])
    with kiri:
        pakai_kamera = st.toggle("Ambil foto dari kamera", key="kamera")
        if pakai_kamera:
            berkas = st.camera_input("Arahkan wajah ke kamera", key="kamera_foto")
        else:
            berkas = st.file_uploader("Upload foto wajah", type=TIPE_FOTO, key="upload_foto")
        sudah_crop = st.checkbox(
            "Gambar sudah berupa crop wajah dari dataset (lewati deteksi wajah)", key="crop_foto",
            help="Centang untuk gambar dari split_bersih / split_oklusi (crop wajah 224×224), supaya diproses "
                 "persis seperti saat evaluasi.")
    if berkas is not None:
        with st.spinner("Menganalisis wajah..."):
            hasil = analisis_foto(kunci_file(berkas), kondisi, tta, sudah_crop, berkas.getvalue())
        if not hasil.get("wajah_terdeteksi"):
            with kanan:
                st.warning("Wajah tidak terdeteksi. Coba foto yang lebih dekat, wajah menghadap kamera, dan "
                           "pencahayaan cukup. Kalau gambar sudah berupa crop wajah, centang opsi di kiri.")
                st.image(du.load_image(berkas.getvalue()), width=360)
        else:
            with kanan:
                kartu_label(hasil)
                tabel_model(hasil)
                if hasil.get("jumlah_wajah", 1) > 1:
                    st.info(f"Terdeteksi {hasil['jumlah_wajah']} wajah; yang dianalisis wajah dengan skor "
                            "deteksi tertinggi.")
            with kiri:
                c1, c2 = st.columns(2)
                if hasil.get("foto_kotak") is not None:
                    c1.image(hasil["foto_kotak"], caption="Foto asli + kotak wajah", width=200)
                c2.image(hasil["wajah"], caption="Wajah yang dianalisis (224×224)", width=200)

# ---------------------------------------------------------------------------- video
with tab_video:
    kiri, kanan = st.columns([5, 6])
    with kiri:
        video = st.file_uploader("Upload video", type=TIPE_VIDEO, key="upload_video")
        n_frames = st.slider("Jumlah frame yang dianalisis", 4, MAX_FRAMES, min(8, MAX_FRAMES), step=4,
                             help="Frame diambil merata dari awal sampai akhir video. Makin banyak makin lama.")
        if det.device.type == "cpu":
            st.caption("Server memakai CPU: sekitar 3–4 detik per frame dengan TTA (lebih cepat kalau TTA dimatikan).")
        if video is not None:
            st.video(video)
    if video is not None:
        mulai = kanan.button("▶️ Analisis video", type="primary")
        kunci_v = (kunci_file(video), kondisi, tta, n_frames)
        if mulai:
            st.session_state["video_aktif"] = kunci_v
        if st.session_state.get("video_aktif") == kunci_v:
            with st.spinner(f"Mendeteksi wajah & menganalisis {n_frames} frame..."):
                hv = analisis_video(kunci_file(video), video.name, kondisi, tta, n_frames, video.getvalue())
            with kanan:
                if not hv.get("wajah_terdeteksi"):
                    st.warning("Tidak ada wajah terdeteksi pada frame yang diambil.")
                else:
                    kartu_label(hv, f"Rata-rata dari {hv['jumlah_frame_wajah']} frame berwajah")
                    tabel_model(hv)
                    st.caption("Threshold dikalibrasi per frame, jadi label video (rata-rata frame) bersifat "
                               "indikatif.")
            if hv.get("wajah_terdeteksi"):
                st.subheader("Probabilitas fake per frame")
                # kolom urut abjad supaya warna sesuai legenda
                grafik = pd.DataFrame({
                    "Ensemble": [r["model"]["ensemble"]["prob_fake"] for r in hv["per_frame"]],
                    "Swin Transformer": [r["model"]["swin"]["prob_fake"] for r in hv["per_frame"]],
                    "Threshold ensemble": [hv["threshold"]] * len(hv["per_frame"]),
                    "XceptionNet": [r["model"]["xception"]["prob_fake"] for r in hv["per_frame"]],
                }, index=pd.Index(hv["frame"], name="frame"))
                st.line_chart(grafik, color=["#111827", "#2563EB", "#DC2626", "#F59E0B"])
                kolom = st.columns(4)
                for i, (idx, wajah, r) in enumerate(zip(hv["frame"], hv["wajah"], hv["per_frame"])):
                    kolom[i % 4].image(wajah, width=150,
                                       caption=f"Frame {idx}: {r['label']} ({r['prob_fake']:.2f})")
        elif not mulai:
            kanan.info("Tekan **Analisis video** untuk memulai.")

# ---------------------------------------------------------------------------- simulasi oklusi
with tab_oklusi:
    st.markdown(
        "Uji ketahanan model seperti di penelitian: wajah diberi **tambalan noise acak** (luas 2–20% wajah) "
        "lalu dikompresi ulang **JPEG kualitas 75**, persis seperti cara membuat data test oklusi. "
        "Dua faktor itu juga ditampilkan terpisah. Wajah asli memakai threshold kondisi *bersih*, tiga versi "
        "lainnya memakai threshold kondisi *oklusi*.")
    kiri, kanan = st.columns([1, 1])
    with kiri:
        berkas_o = st.file_uploader("Upload foto wajah", type=TIPE_FOTO, key="upload_oklusi")
        crop_o = st.checkbox("Gambar sudah berupa crop wajah dari dataset (lewati deteksi wajah)", key="crop_oklusi")
    with kanan:
        if "seed_oklusi" not in st.session_state:
            st.session_state["seed_oklusi"] = 0
        if st.button("🎲 Tambalan acak baru"):
            st.session_state["seed_oklusi"] += 1
        st.caption(f"Nomor tambalan: {st.session_state['seed_oklusi']} (nomor sama → tambalan sama)")
        st.caption("**JPEG 75 saja** = hanya kompresi ulang · **Tambalan saja** = hanya tambalan noise · "
                   "**Oklusi penuh** = tambalan + JPEG 75 (sama dengan data test oklusi).")
    if berkas_o is not None:
        with st.spinner("Membuat versi teroklusi & menganalisis..."):
            wajah, info = crop_wajah(kunci_file(berkas_o), crop_o, berkas_o.getvalue())
            if wajah is not None:
                ho = analisis_oklusi(f"{kunci_file(berkas_o)}|{crop_o}", st.session_state["seed_oklusi"], tta, wajah)
        if wajah is None:
            st.warning("Wajah tidak terdeteksi. Coba foto lain, atau centang opsi crop kalau gambar sudah "
                       "berupa crop wajah.")
        else:
            kolom = st.columns(4)
            for c, (k, (judul, kd)) in zip(kolom, NAMA_VARIASI.items()):
                r = ho["hasil"][k]
                c.image(ho["gambar"][k], width=200, caption=f"{judul} (threshold {kd})")
                warna = "red" if r["label"] == "FAKE" else "green"
                c.markdown(f"**:{warna}[{r['label']}]** · p fake = {r['prob_fake']:.3f}")
            baris = []
            for m in URUTAN_MODEL:
                b = {"Model": NAMA_PENDEK[m]}
                for k, (judul, _) in NAMA_VARIASI.items():
                    rm = ho["hasil"][k]["model"][m]
                    b[judul] = f"{rm['prob_fake']:.3f} ({rm['label']})"
                b["Δ prob (oklusi penuh − asli)"] = (ho["hasil"]["oklusi_penuh"]["model"][m]["prob_fake"]
                                                     - ho["hasil"]["asli"]["model"][m]["prob_fake"])
                baris.append(b)
            st.dataframe(pd.DataFrame(baris), hide_index=True,
                         column_config={"Δ prob (oklusi penuh − asli)": st.column_config.NumberColumn(format="%+.3f")})
            st.caption("Isi sel: probabilitas fake (label). Untuk gambar asli FAKE, Δ negatif berarti oklusi "
                       "membuat model kurang yakin bahwa wajah itu palsu.")

# ---------------------------------------------------------------------------- info model
with tab_info:
    st.subheader("Alur inferensi")
    st.markdown(
        "1. Deteksi wajah dengan **MediaPipe** (blaze_face_short_range), ambil wajah dengan skor tertinggi.\n"
        "2. Crop dengan margin 20%, resize 224×224, normalisasi min-max, simpan-muat JPEG 95 "
        "(sama dengan dataset).\n"
        f"3. Resize ke input tiap model: XceptionNet {CFG['models']['xception']['image_size']}px, "
        f"Swin Transformer {CFG['models']['swin']['image_size']}px.\n"
        f"4. TTA: {', '.join(CFG['tta']['views'])} (zoom {CFG['tta']['zoom']}x), lalu rata-rata antar run "
        f"seed {CFG.get('seeds', '-')}.\n"
        "5. Ensemble berbobot, lalu label memakai threshold sesuai kondisi (bersih / oklusi).")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Bobot ensemble")
        st.dataframe(pd.DataFrame(CFG["ensemble"]["bobot"]).T.rename(
            columns={"xception": "XceptionNet", "swin": "Swin"}), column_config={
            "XceptionNet": st.column_config.NumberColumn(format="%.2f"),
            "Swin": st.column_config.NumberColumn(format="%.2f")})
    with c2:
        st.subheader("Threshold")
        th = pd.DataFrame({CFG["label_model"][k]: {kd: CFG["threshold"][k][kd] for kd in NAMA_KONDISI}
                           for k in URUTAN_MODEL}).T
        st.dataframe(th, column_config={kd: st.column_config.NumberColumn(format="%.2f") for kd in NAMA_KONDISI})

    if CFG.get("metrik_test"):
        st.subheader("Hasil evaluasi pada data test")
        met = pd.DataFrame(CFG["metrik_test"]).rename(columns={"model": "Model", "variant": "Kondisi"})
        st.dataframe(met, hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.4f")
            for c in ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"] if c in met.columns})

    st.subheader("Batasan")
    st.markdown(
        "- Model dilatih pada wajah dari video FaceForensics++ (kompresi c23). Pada foto/video dari sumber lain "
        "(kamera HP, media sosial, filter) hasilnya bisa berbeda dari angka evaluasi.\n"
        "- Hanya wajah dengan skor deteksi tertinggi yang dianalisis.\n"
        "- Label video adalah rata-rata beberapa frame; threshold dikalibrasi pada level frame.\n"
        "- Hasil demo bersifat indikatif, bukan bukti forensik.")
