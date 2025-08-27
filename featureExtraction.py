import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import numpy as np
import os

def extract_features_from_all_folders(base_frames_dir, base_output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load ResNet18 and remove final classifier
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval().to(device)

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Walk through each subfolder in base_frames_dir
    for folder_name in sorted(os.listdir(base_frames_dir)):
        folder_path = os.path.join(base_frames_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue  # Skip files, only process directories

        print(f"📂 Processing folder: {folder_name}")
        features = []

        with torch.no_grad():
            for file in sorted(os.listdir(folder_path)):
                img_path = os.path.join(folder_path, file)
                if not os.path.isfile(img_path):
                    continue
                try:
                    img = Image.open(img_path).convert("RGB")
                except Exception as e:
                    print(f"❌ Could not open image {img_path}: {e}")
                    continue

                input_tensor = preprocess(img).unsqueeze(0).to(device)
                output = model(input_tensor)
                feature_vector = output.view(-1).cpu().numpy()
                features.append(feature_vector)

        features = np.array(features)
        os.makedirs(base_output_dir, exist_ok=True)
        output_path = os.path.join(base_output_dir, f"{folder_name}.npy")
        np.save(output_path, features)
        print(f"✅ Saved features to {output_path}")

# Example usage
extract_features_from_all_folders("frames/normal", "features/normal")