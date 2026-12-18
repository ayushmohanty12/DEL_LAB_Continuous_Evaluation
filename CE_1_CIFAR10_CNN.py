"""
DEL Continuous Evaluation 1
CIFAR-10 CNN, Huggest Face Hub, NumPy convolution and max pooling.

Install:
pip install numpy matplotlib torch torchvision datasets huggingface_hub pillow
Run:
python CE_1_CIFAR10_CNN.py
The required split is 10,000 train + 2,000 validation + 2,000 test images.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset
from huggingface_hub import HfApi

# ------------------------------------------------------------
# 1. Device and Hugging Face Hub / dataset / model-card intro
# ------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

print("\nHugging Face Hub")
print("The Hub hosts datasets, pretrained models and their model cards.")
try:
    api = HfApi()
    dataset_info = api.dataset_info("uoft-cs/cifar10")
    print("Dataset repository:", dataset_info.id)
    print("Dataset card preview:", (dataset_info.description or "No description")[:300])
except Exception as error:
    print("Could not retrieve Hub metadata (internet/login may be unavailable):", error)

# ------------------------------------------------------------
# 2. Load CIFAR-10 and make the exact requested subsets
# ------------------------------------------------------------
print("\nLoading CIFAR-10 from Hugging Face Datasets...")
raw = load_dataset("uoft-cs/cifar10")

# This repository normally has train and test splits.
train_source = raw["train"].shuffle(seed=42)
test_source = raw["test"].shuffle(seed=42)

train_rows = train_source.select(range(10_000))
val_rows = train_source.select(range(10_000, 12_000))
test_rows = test_source.select(range(2_000))

transform = transforms.Compose([transforms.ToTensor()])

class CIFAR10Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # The Hub dataset image column is commonly named "img".
        image = row.get("img", row.get("image"))
        label = row.get("label")
        if not isinstance(image, torch.Tensor):
            image = transform(image.convert("RGB"))
        return image, int(label)

train_ds = CIFAR10Rows(train_rows)
val_ds = CIFAR10Rows(val_rows)
test_ds = CIFAR10Rows(test_rows)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

print("Training:", len(train_ds), "| Validation:", len(val_ds), "| Testing:", len(test_ds))

# ------------------------------------------------------------
# 3. NumPy single-channel convolution and max pooling
# ------------------------------------------------------------
def convolution2d(image, kernel, stride=1, padding=0):
    """Valid 2-D convolution/cross-correlation for a small matrix."""
    image = np.pad(image, ((padding, padding), (padding, padding)))
    kh, kw = kernel.shape
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    output = np.zeros((out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            patch = image[row*stride:row*stride+kh,
                          col*stride:col*stride+kw]
            output[row, col] = np.sum(patch * kernel)
    return output

def max_pool2d(image, pool_size=2, stride=2):
    out_h = (image.shape[0] - pool_size) // stride + 1
    out_w = (image.shape[1] - pool_size) // stride + 1
    output = np.zeros((out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            patch = image[row*stride:row*stride+pool_size,
                          col*stride:col*stride+pool_size]
            output[row, col] = np.max(patch)
    return output

small = np.array([[1, 2, 3, 4],
                  [5, 6, 7, 8],
                  [9, 10, 11, 12],
                  [13, 14, 15, 16]])
kernel = np.array([[1, 0], [0, -1]])
print("\nInput matrix:\n", small)
print("Convolution:\n", convolution2d(small, kernel, stride=1, padding=0))
print("Max pooling:\n", max_pool2d(small))

# Output-size formula: floor((N + 2P - K) / S) + 1
for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1)]:
    n = 32
    print(f"Input {n}, kernel {k}, stride {s}, padding {p} ->",
          (n + 2*p - k)//s + 1)

# ------------------------------------------------------------
# 4. Basic CNN for CIFAR-10
# ------------------------------------------------------------
class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 32 x 32 -> 16 x 16
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)           # 16 x 16 -> 8 x 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = BasicCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def evaluate(loader):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / len(loader), 100 * correct / total

# Keep epochs small for a practical lab demonstration; increase if needed.
EPOCHS = 3
train_losses, val_accuracies = [], []

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    val_loss, val_acc = evaluate(val_loader)
    train_losses.append(train_loss)
    val_accuracies.append(val_acc)
    print(f"Epoch {epoch+1}/{EPOCHS}: train loss={train_loss:.4f}, "
          f"validation loss={val_loss:.4f}, validation accuracy={val_acc:.2f}%")

test_loss, test_acc = evaluate(test_loader)
print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.2f}%")

# ------------------------------------------------------------
# 5. Learning curves, confusion matrix and example predictions
# ------------------------------------------------------------
plt.figure()
plt.plot(range(1, EPOCHS+1), train_losses, marker="o", label="Training loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training learning curve")
plt.legend()
plt.tight_layout()
plt.savefig("ce1_training_loss.png")
plt.show()

class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
confusion = np.zeros((10, 10), dtype=int)
model.eval()
example_images, example_labels, example_preds = [], [], []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(1).cpu()
        for actual, predicted in zip(labels, predictions):
            confusion[int(actual), int(predicted)] += 1
        if len(example_images) < 8:
            for image, label, pred in zip(images, labels, predictions):
                if len(example_images) == 8:
                    break
                example_images.append(image)
                example_labels.append(int(label))
                example_preds.append(int(pred))

plt.figure(figsize=(8, 7))
plt.imshow(confusion, cmap="Blues")
plt.title("CIFAR-10 Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(10), class_names, rotation=45)
plt.yticks(range(10), class_names)
plt.colorbar()
plt.tight_layout()
plt.savefig("ce1_confusion_matrix.png")
plt.show()

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, image, label, pred in zip(axes.flat, example_images, example_labels, example_preds):
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(f"True: {class_names[label]}\nPred: {class_names[pred]}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("ce1_example_predictions.png")
plt.show()

torch.save(model.state_dict(), "ce1_cifar10_cnn.pth")
print("Saved model weights to ce1_cifar10_cnn.pth")
