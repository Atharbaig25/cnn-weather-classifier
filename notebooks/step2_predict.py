import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pickle
import sys
import os

# ── Load class names ───────────────────────────────────
with open('models/class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

print("Classes:", class_names)

# ── Load model ─────────────────────────────────────────
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load('models/cnn_model.pth', 
                      map_location='cpu'))
model.eval()
print("✓ Model loaded!")

# ── Transform for prediction ───────────────────────────
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ── Predict function ───────────────────────────────────
def predict_image(image_path):
    image     = Image.open(image_path).convert('RGB')
    tensor    = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs     = model(tensor)
        probs       = torch.softmax(outputs, dim=1)[0]
        confidence, predicted = probs.max(0)
    
    print("\n" + "="*40)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Prediction: {class_names[predicted].upper()}")
    print(f"Confidence: {confidence.item()*100:.1f}%")
    print("\nAll probabilities:")
    for i, (cls, prob) in enumerate(
            zip(class_names, probs)):
        bar = '█' * int(prob.item() * 20)
        print(f"  {cls:<10} {bar} {prob.item()*100:.1f}%")
    print("="*40)

# ── Test with sample images ────────────────────────────
print("\nTesting with sample images...")

# Test one image from each class
for cls in class_names:
    folder = f"data/{cls}"
    images = os.listdir(folder)
    if images:
        img_path = f"{folder}/{images[0]}"
        predict_image(img_path)