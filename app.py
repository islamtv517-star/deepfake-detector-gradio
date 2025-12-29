import torch
import gradio as gr
from transformers import SiglipForImageClassification
from huggingface_hub import hf_hub_download
from PIL import Image
import torchvision.transforms as T
import os

# ================= CONFIG =================
MODEL_REPO = "waleeyd/deepfake-detector"
MODEL_FILE = "model.safetensors"
CACHE_DIR = "./model_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

ID2LABEL = {
    0: "Artificial",
    1: "Deepfake",
    2: "Real"
}

device = "cuda" if torch.cuda.is_available() else "cpu"

# ================= LOAD MODEL =================
print("Downloading model from Hugging Face...")
model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, cache_dir=CACHE_DIR)
print(f"Model downloaded to {model_path}")

model = SiglipForImageClassification.from_pretrained(
    model_path,
    torch_dtype=torch.float32
).to(device)
model.eval()

# ================= IMAGE PREPROCESS =================
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ================= PREDICTION FUNCTION =================
def classify_image(image):
    if image is None:
        return "No image"

    image = Image.fromarray(image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(pixel_values=tensor)
        probs = torch.softmax(outputs.logits, dim=1).squeeze()

    return {ID2LABEL[i]: float(probs[i]) for i in range(3)}

# ================= UI =================
app = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="AI vs Deepfake vs Real",
    description="Upload an image to detect whether it is AI-generated, a deepfake, or real."
)

if __name__ == "__main__":
    # Use 0.0.0.0 to allow Railway or Docker to access
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
