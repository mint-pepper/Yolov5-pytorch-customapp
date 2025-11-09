import gradio as gr
import torch
import yolo
import numpy as np
from collections import deque
from PIL import Image
import torchvision.transforms.functional as F
import os, time
from yolo.visualize import show_single2

# ======================
# 1️⃣ Model Setup
# ======================
use_cuda = True  # set to False if you want CPU-only
dataset = "coco"
file_root = "Traffic-Sign-Indonesia-2/test"
ann_file = "Traffic-Sign-Indonesia-2/test/_annotations.coco.json"
output_dir = "output_dir"
# ckpt_path = "ckpts/yolov5s_coco-24.pth"

classes = (
    "Dilarang Berhenti",
    "Dilarang Masuk",
    "Dilarang Parkir",
    "Lampu Hijau",
    "Lampu Kuning",
    "Lampu Merah",
    "Larangan Belok Kanan",
    "Larangan Belok Kiri",
    "Larangan Berjalan Terus Wajib Berhenti Sesaat",
    "Larangan Memutar Balik",
    "Peringatan Alat Pemberi Isyarat Lalu Lintas",
    "Peringatan Banyak Pejalan Kaki Menggunakan Zebra Cross",
    "Peringatan Hati-Hati",
    "Peringatan Pintu Perlintasan Kereta Api",
    "Peringatan Simpang Tiga Sisi Kiri",
    "Perintah Masuk Jalur Kiri",
    "Perintah Pilihan Memasuki Salah Satu Jalur",
    "Petunjuk Area Parkir",
    "Petunjuk Lokasi Pemberhentian Bus",
    "Petunjuk Lokasi Putar Balik",
    "Petunjuk Penyeberangan Pejalan Kaki"
)

if not os.path.exists(output_dir):
    os.mkdir(output_dir)


def load_model(ckpt_file):
    global model
    if ckpt_file is None:
        return "Please upload a .pth file."

    ckpt_path = ckpt_file.name
    print(f"[INFO] Loading model from {ckpt_path}")

    model = yolo.YOLOv5(22, img_sizes=(640, 640), score_thresh=0.25)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if "ema" in checkpoint:
        model.load_state_dict(checkpoint["ema"][0])
    else:
        model.load_state_dict(checkpoint)
    model.to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return f"✅ Model loaded successfully: {ckpt_path}"

device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")
cuda = device.type == "cuda"
if cuda:
    yolo.get_gpu_prop(show=True)
print(f"\n[INFO] Using device: {device}")

ds = yolo.datasets(dataset, file_root, ann_file, train=True)

# ======================
# 2️⃣ Preprocessing + Visualization
# ======================
def preprocess_tensor(img: torch.Tensor):
    img = F.center_crop(img, [640, 640])
    img = F.resize(img, [640, 640])
    if img.dtype != torch.float32:
        img = img.float() / 255.0
    return img


def infer_batch_images(model, imgs, batch_size=8):
    annotated = []
    with torch.no_grad():
        tensors = [preprocess_tensor(img).to(device) for img in imgs]
        results, _ = model(tensors)
        for i, res in enumerate(results):
            pil = show_single2(tensors[i].cpu(), res, ds.classes)
            annotated.append(pil)
    return annotated

def infer_single_image2(model, yolo, img_tensor):
    # model.eval()

    img_tensor = preprocess_tensor(img_tensor)
    with torch.no_grad():
        results, losses = model([img_tensor])
        print(results, losses)

    return show_single2(img_tensor, results[0], ds.classes)
    # yolo.show([img_tensor[0]], results, ds.classes, [save_path])
    # return save_path

# ======================
# 3️⃣ Real-time Webcam
# ======================
frame_buffer = deque()
last_yield_time = time.time()
BATCH_SIZE = 8
TARGET_FPS = 10

def infer_webcam_batched(frame):
    global frame_buffer, last_yield_time

    try:
        img_tensor = torch.from_numpy(frame).permute(2, 0, 1)
    except Exception:
        return frame

    frame_buffer.append(img_tensor)
    now = time.time()
    if len(frame_buffer) >= BATCH_SIZE or (now - last_yield_time) > (1.0 / TARGET_FPS):
        last_yield_time = now
        imgs = list(frame_buffer)
        frame_buffer.clear()

        annotated_pils = infer_batch_images(model, imgs)
        if len(annotated_pils) > 0:
            annotated_np = np.array(annotated_pils[-1])
            return annotated_np
    return frame


# ======================
# 4️⃣ Gradio UI
# ======================
ui = gr.Blocks()

with ui:
    gr.Markdown("# 🧠 YOLOv5 Live Inference Demo")
    gr.Markdown("Upload your model checkpoint (.pth), then start webcam inference.")

    ckpt_file = gr.File(label="Upload model (.pth)")
    load_btn = gr.Button("Load Model")
    status = gr.Textbox(label="Model status", interactive=False)

    load_btn.click(load_model, inputs=[ckpt_file], outputs=[status])

    with gr.Row():
        webcam = gr.Image(sources=["webcam"], streaming=True, label="Live Webcam")
        output = gr.Image(streaming=True, label="Model Output")

    webcam.stream(infer_webcam_batched, inputs=[webcam], outputs=[output])

ui.launch()
