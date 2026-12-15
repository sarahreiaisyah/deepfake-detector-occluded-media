"""
deepfake_detector.py - modul inferensi deteksi deepfake (Swin Transformer + XceptionNet + Ensemble) untuk demo web.

Dibuat otomatis oleh notebook Training_Evaluasi_Model_Local (bagian "Ekspor Model untuk Demo Web") dan
disalin ke folder ekspor bersama bobot model & detector_config.json. Langkah-langkahnya SAMA dengan pipeline
penelitian, supaya hasil demo konsisten dengan hasil evaluasi:

  foto/frame -> deteksi wajah MediaPipe (skor tertinggi) -> crop + margin 20% -> resize 224x224
  -> normalisasi min-max -> simpan-muat JPEG kualitas 95 (seperti file hasil crop di dataset)
  -> resize ke input tiap model -> TTA (rata-rata beberapa view) -> rata-rata semua run (seed) model itu
  -> probabilitas FAKE tiap model -> ensemble berbobot -> label memakai threshold sesuai kondisi ("bersih"/"oklusi")

Contoh pemakaian:
    from deepfake_detector import DeepfakeDetector
    det = DeepfakeDetector("folder_ekspor")            # folder berisi detector_config.json & bobot model
    hasil = det.predict_image("foto.jpg")              # foto biasa: wajah dideteksi & di-crop otomatis
    print(hasil["label"], hasil["prob_fake"])          # label & probabilitas ensemble
    hasil = det.predict_image("foto.jpg", condition="oklusi")   # kalau wajah tertutup sebagian
    hasil = det.predict_video("video.mp4", n_frames=8)          # rata-rata beberapa frame video

Kebutuhan: torch, torchvision, timm, pillow, numpy.
Deteksi wajah & video juga butuh: opencv-python, mediapipe.
"""
import json
import os
import urllib.request

import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image

KONDISI_VALID = ("bersih", "oklusi")


def to_rgb_array(image):
    """Path file / PIL.Image / numpy array -> numpy uint8 RGB berukuran (H, W, 3)."""
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint8))


def jpeg_roundtrip(rgb, quality, decoder="pil"):
    """Simpan-muat JPEG di memori, meniru pipeline dataset: file disimpan dengan cv2.imwrite, lalu dibaca
    ulang dengan PIL (hasil crop, saat training) atau cv2 (frame video, saat crop). Input/output: numpy RGB."""
    import io
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Gagal meng-encode JPEG")
    if decoder == "pil":
        return np.array(Image.open(io.BytesIO(buf.tobytes())).convert("RGB"))
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class FaceCropper:
    """Deteksi & crop wajah dengan prosedur yang sama seperti Deteksi_Wajah_Crop.ipynb (MediaPipe Tasks,
    model blaze_face_short_range): wajah dengan skor tertinggi, margin 20%, resize 224x224, normalisasi
    min-max, lalu JPEG kualitas 95. Model .tflite diunduh otomatis kalau belum ada."""

    def __init__(self, model_path, model_url=None, margin_ratio=0.2, target_size=224, min_confidence=0.5,
                 jpeg_quality=95, detector=None):
        import cv2
        self.cv2 = cv2
        self.margin_ratio = margin_ratio
        self.target_size = target_size
        self.jpeg_quality = jpeg_quality
        self.mp = None
        if detector is not None:            # detektor lain (mis. untuk pengujian) dengan method detect(rgb)
            self.detector = detector
            return
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(model_path):
            if not model_url:
                raise FileNotFoundError(f"Model deteksi wajah tidak ditemukan: {model_path}")
            os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
            urllib.request.urlretrieve(model_url, model_path)
        options = vision.FaceDetectorOptions(base_options=mp_python.BaseOptions(model_asset_path=model_path),
                                             min_detection_confidence=min_confidence)
        self.detector = vision.FaceDetector.create_from_options(options)
        self.mp = mp

    def crop(self, image):
        """Return (wajah PIL 224x224 atau None, info). Info berisi status deteksi, kotak wajah & skornya."""
        cv2 = self.cv2
        rgb = to_rgb_array(image)
        h, w = rgb.shape[:2]
        query = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb) if self.mp else rgb
        detections = self.detector.detect(query).detections
        if not detections:
            return None, {"wajah_terdeteksi": False, "jumlah_wajah": 0}

        det = max(detections, key=lambda d: d.categories[0].score)
        bb = det.bounding_box                                   # piksel absolut
        x1, y1 = int(bb.origin_x), int(bb.origin_y)
        bw, bh = int(bb.width), int(bb.height)
        x2, y2 = x1 + bw, y1 + bh
        mx, my = int(bw * self.margin_ratio), int(bh * self.margin_ratio)
        x1, y1 = max(0, x1 - mx), max(0, y1 - my)
        x2, y2 = min(w, x2 + mx), min(h, y2 + my)
        face = rgb[y1:y2, x1:x2]
        if face.size == 0:
            return None, {"wajah_terdeteksi": False, "jumlah_wajah": len(detections)}

        face = cv2.resize(face, (self.target_size, self.target_size))
        face = cv2.normalize(face, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
        face = jpeg_roundtrip(face, self.jpeg_quality)
        info = {"wajah_terdeteksi": True, "jumlah_wajah": len(detections),
                "kotak_wajah": [x1, y1, x2, y2], "skor_deteksi": float(det.categories[0].score)}
        return Image.fromarray(face), info


class DeepfakeDetector:
    """Muat model hasil ekspor notebook dan lakukan prediksi real/fake.

    Semua method predict_* mengembalikan dict:
      label (REAL/FAKE, dari ensemble), prob_fake, threshold, kondisi,
      model: {xception/swin/ensemble: {nama, prob_fake, threshold, label}}
    """

    def __init__(self, export_dir, device=None, use_tta=None, face_detector=None):
        self.export_dir = export_dir
        with open(os.path.join(export_dir, "detector_config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        cfg = self.config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        use_tta = cfg["tta"]["aktif"] if use_tta is None else use_tta
        self.tta_views = cfg["tta"]["views"] if use_tta else ["asli"]
        self.tta_zoom = cfg["tta"]["zoom"]
        self.model_keys = list(cfg["models"])
        self.all_keys = self.model_keys + ["ensemble"]

        self.models, self.transforms = {}, {}
        for key, m in cfg["models"].items():
            files = m["weights"] if isinstance(m["weights"], list) else [m["weights"]]
            members = []                                    # satu model per run (seed)
            for weight_file in files:
                net = timm.create_model(m["timm_name"], pretrained=False, num_classes=cfg["num_classes"],
                                        **m.get("extra_kwargs", {}))
                net.load_state_dict(torch.load(os.path.join(export_dir, weight_file), map_location="cpu"))
                members.append(net.to(self.device).eval())
            self.models[key] = members
            self.transforms[key] = T.Compose([
                T.Resize((m["image_size"], m["image_size"])),
                T.ToTensor(),
                T.Normalize(cfg["normalisasi"]["mean"], cfg["normalisasi"]["std"]),
            ])
        self._face_detector = face_detector
        self._cropper = None

    # ------------------------------------------------------------------ util
    @property
    def cropper(self):
        """FaceCropper dibuat saat pertama dipakai (mediapipe hanya dibutuhkan untuk deteksi wajah)."""
        if self._cropper is None:
            fc = self.config["face_crop"]
            self._cropper = FaceCropper(os.path.join(self.export_dir, fc["model_file"]), fc.get("model_url"),
                                        fc["margin_ratio"], fc["target_size"], fc["min_confidence"],
                                        fc["jpeg_quality"], detector=self._face_detector)
        return self._cropper

    def _check_condition(self, condition):
        if condition not in KONDISI_VALID:
            raise ValueError(f"condition harus salah satu dari {KONDISI_VALID}, bukan {condition!r}")
        return condition

    def _tta_view(self, imgs, view):
        """Sama dengan _tta_view di notebook: zoom = perbesar lalu potong tengah, flip = cermin horizontal."""
        if view.startswith("zoom"):
            h, w = imgs.shape[-2:]
            nh, nw = int(round(h * self.tta_zoom)), int(round(w * self.tta_zoom))
            imgs = torch.nn.functional.interpolate(imgs, size=(nh, nw), mode="bilinear", align_corners=False)
            top, left = (nh - h) // 2, (nw - w) // 2
            imgs = imgs[..., top:top + h, left:left + w]
        if view.endswith("flip"):
            imgs = torch.flip(imgs, dims=[3])
        return imgs

    @torch.no_grad()
    def _probs(self, key, faces, batch_size):
        members, tf = self.models[key], self.transforms[key]
        out = []
        for i in range(0, len(faces), batch_size):
            x = torch.stack([tf(f.convert("RGB")) for f in faces[i:i + batch_size]]).to(self.device)
            # rata-rata TTA per run, lalu rata-rata antar run (urutan sama dengan predict() di notebook)
            p = torch.stack([
                torch.stack([torch.softmax(net(self._tta_view(x, v)), dim=1)[:, 1] for v in self.tta_views]).mean(dim=0)
                for net in members]).mean(dim=0)
            out.append(p.cpu().numpy())
        return np.concatenate(out)

    def _result(self, probs, condition):
        per_model = {}
        for k in self.all_keys:
            t = float(self.config["threshold"][k][condition])
            p = float(probs[k])
            per_model[k] = {"nama": self.config["label_model"][k], "prob_fake": p, "threshold": t,
                            "label": "FAKE" if p >= t else "REAL"}
        ens = per_model["ensemble"]
        return {"label": ens["label"], "prob_fake": ens["prob_fake"], "threshold": ens["threshold"],
                "kondisi": condition, "model": per_model}

    # ------------------------------------------------------------------ API
    def predict_faces(self, faces, condition="bersih", batch_size=16):
        """Untuk gambar wajah yang SUDAH di-crop (seperti data training, 224x224). Return list hasil."""
        condition = self._check_condition(condition)
        faces = [f if isinstance(f, Image.Image) else Image.fromarray(to_rgb_array(f)) for f in faces]
        if not faces:
            return []
        probs = {k: self._probs(k, faces, batch_size) for k in self.model_keys}
        weights = self.config["ensemble"]["bobot"][condition]
        probs["ensemble"] = sum(weights[k] * probs[k] for k in self.model_keys)
        return [self._result({k: probs[k][i] for k in self.all_keys}, condition) for i in range(len(faces))]

    def predict_face(self, face, condition="bersih"):
        """Satu gambar wajah yang sudah di-crop."""
        return self.predict_faces([face], condition)[0]

    def predict_image(self, image, condition="bersih"):
        """Foto biasa (path / PIL / numpy RGB): wajah dideteksi & di-crop otomatis lalu diprediksi.
        Hasil juga berisi 'wajah' (PIL hasil crop) dan 'kotak_wajah' [x1, y1, x2, y2] untuk ditampilkan."""
        face, info = self.cropper.crop(image)
        if face is None:
            return {**info, "label": None, "prob_fake": None, "pesan": "Wajah tidak terdeteksi"}
        hasil = self.predict_face(face, condition)
        hasil.update(info)
        hasil["wajah"] = face
        return hasil

    def predict_video(self, video_path, n_frames=8, condition="bersih"):
        """Ambil n_frames tersebar merata dari video (disimpan-muat JPEG 95 seperti tahap ekstraksi frame),
        crop wajahnya, lalu rata-ratakan probabilitas antar frame. Threshold yang dipakai tetap threshold
        level frame hasil kalibrasi, jadi label video ini bersifat indikatif."""
        import cv2
        condition = self._check_condition(condition)
        jpeg_q = self.config["face_crop"].get("jpeg_quality_frame", 95)
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.unique(np.linspace(0, max(total - 1, 0), num=n_frames).astype(int)) if total > 0 else []
        faces, frame_ids = [], []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = jpeg_roundtrip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), jpeg_q, decoder="cv2")
            face, _ = self.cropper.crop(rgb)
            if face is not None:
                faces.append(face)
                frame_ids.append(int(idx))
        cap.release()
        if not faces:
            return {"wajah_terdeteksi": False, "label": None, "prob_fake": None,
                    "pesan": "Tidak ada wajah terdeteksi pada frame yang diambil"}

        per_frame = self.predict_faces(faces, condition)
        mean_probs = {k: float(np.mean([r["model"][k]["prob_fake"] for r in per_frame])) for k in self.all_keys}
        hasil = self._result(mean_probs, condition)
        hasil.update({"wajah_terdeteksi": True, "jumlah_frame_wajah": len(faces), "frame": frame_ids,
                      "per_frame": per_frame, "wajah": faces})
        return hasil
