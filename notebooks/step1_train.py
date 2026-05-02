import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

print("PyTorch version:", torch.__version__)
print("Starting CNN training...\n")

# ── Settings ───────────────────────────────────────────
DATA_DIR   = "data"          # images are in current folder
IMG_SIZE   = 150          # resize all images to 150x150
BATCH_SIZE = 32           # process 32 images at a time
EPOCHS     = 10           # train for 10 rounds
NUM_CLASS  = 4            # cloudy, rain, shine, sunrise

# ── Data transforms ────────────────────────────────────
# Training: augment images to make model stronger
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),    # randomly flip image
    transforms.RandomRotation(10),        # randomly rotate
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),                # convert to tensor
    transforms.Normalize(                 # normalize pixels
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Testing: just resize and normalize
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ── Load dataset ───────────────────────────────────────
print("Loading images...")
full_dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=train_transform
)

print(f"Classes found: {full_dataset.classes}")
print(f"Total images:  {len(full_dataset)}")

# ── Split into train and test ──────────────────────────
train_size = int(0.8 * len(full_dataset))
test_size  = len(full_dataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(
    full_dataset, [train_size, test_size]
)

test_dataset.dataset.transform = test_transform

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
test_loader  = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

print(f"Training images: {train_size}")
print(f"Testing images:  {test_size}")

# ── Build CNN model ────────────────────────────────────
# We use ResNet18 — a proven CNN architecture
# Pre-trained on ImageNet (1.2 million images)
# We just retrain the last layer for our 4 classes
# This is called Transfer Learning

print("\nBuilding CNN model (ResNet18 with Transfer Learning)...")

model = models.resnet18(weights='IMAGENET1K_V1')

# Freeze all layers except the last one
for param in model.parameters():
    param.requires_grad = False

# Replace last layer with our 4-class output
model.fc = nn.Linear(model.fc.in_features, NUM_CLASS)

print("Model ready!")
print(f"Training only the final layer for {NUM_CLASS} classes")

# ── Loss function and optimizer ────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# ── Training loop ──────────────────────────────────────
print("\n" + "="*50)
print("TRAINING STARTED:")
print("="*50)

train_losses = []
train_accs   = []
test_accs    = []

for epoch in range(EPOCHS):
    model.train()
    running_loss    = 0.0
    correct = total = 0

    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted  = outputs.max(1)
        total        += labels.size(0)
        correct      += predicted.eq(labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc  = 100. * correct / total

    # Evaluate on test set
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs    = model(images)
            _, predicted = outputs.max(1)
            total     += labels.size(0)
            correct   += predicted.eq(labels).sum().item()

    test_acc = 100. * correct / total

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
          f"Loss: {train_loss:.4f} | "
          f"Train Acc: {train_acc:.1f}% | "
          f"Test Acc: {test_acc:.1f}%")

# ── Save model ─────────────────────────────────────────
torch.save(model.state_dict(), 'models/cnn_model.pth')
print("\n✓ Model saved to models/cnn_model.pth")

# ── Save class names ───────────────────────────────────
with open('models/class_names.pkl', 'wb') as f:
    pickle.dump(full_dataset.classes, f)
print("✓ Class names saved")

# ── Plot training curves ───────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(range(1, EPOCHS+1), train_losses, 
         'b-o', linewidth=2, markersize=5)
ax1.set_title('Training Loss', fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.grid(True, alpha=0.3)

ax2.plot(range(1, EPOCHS+1), train_accs, 
         'b-o', linewidth=2, label='Train', markersize=5)
ax2.plot(range(1, EPOCHS+1), test_accs,  
         'r-o', linewidth=2, label='Test',  markersize=5)
ax2.set_title('Accuracy over Epochs', fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy %')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/training_curves.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("✓ Training curves saved to outputs/training_curves.png")

print("\n" + "="*50)
print(f"FINAL RESULTS:")
print(f"Best Test Accuracy: {max(test_accs):.1f}%")
print("="*50)
plt.show()
print("\n✓ Training complete!")