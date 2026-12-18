"""
DEL Continuous Evaluation 2
Residual connections, augmentation, batch normalization, transfer learning,
frozen feature extraction vs partial fine-tuning, feature maps and Grad-CAM.

Install:
pip install torch torchvision matplotlib numpy
Run:
python CE_2_Residual_CNN_Transfer_Learning.py
Internet is required the first time pretrained ResNet18 weights are downloaded.
"""

import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ------------------------------------------------------------
# 1. Data augmentation and CIFAR-10 subset
# ------------------------------------------------------------
# ResNet18 pretrained weights expect 224x224 RGB images and ImageNet normalization.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=8),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_full = datasets.CIFAR10("./data", train=True, download=True,
                              transform=train_transform)
test_full = datasets.CIFAR10("./data", train=False, download=True,
                             transform=test_transform)

# A manageable, reproducible subset for a lab run.
train_set = Subset(train_full, range(5000))
val_set = Subset(datasets.CIFAR10("./data", train=True, download=True,
                                  transform=test_transform), range(5000, 6000))
test_set = Subset(test_full, range(1000))

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32)
test_loader = DataLoader(test_set, batch_size=32)

# ------------------------------------------------------------
# 2. Pretrained lightweight CNN with residual connections
# ------------------------------------------------------------
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# ResNet18 uses residual/skip connections in its BasicBlock layers.
# Batch normalization is included throughout the pretrained network.
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 10)
model = model.to(DEVICE)

# ------------------------------------------------------------
# 3. Training and evaluation helpers
# ------------------------------------------------------------
criterion = nn.CrossEntropyLoss()

def run_epoch(loader, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), 100 * correct / total

# ------------------------------------------------------------
# 4. Experiment A: frozen feature extraction
# ------------------------------------------------------------
for parameter in model.parameters():
    parameter.requires_grad = False
for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
frozen_history = []
for epoch in range(2):
    train_loss, train_acc = run_epoch(train_loader, optimizer)
    val_loss, val_acc = run_epoch(val_loader)
    frozen_history.append(val_acc)
    print(f"[Frozen] Epoch {epoch+1}: train acc={train_acc:.2f}%, "
          f"val acc={val_acc:.2f}%")

frozen_model_state = copy.deepcopy(model.state_dict())

# ------------------------------------------------------------
# 5. Experiment B: partial fine-tuning (layer4 + classifier)
# ------------------------------------------------------------
for parameter in model.parameters():
    parameter.requires_grad = False
for parameter in model.layer4.parameters():
    parameter.requires_grad = True
for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001
)
finetune_history = []
for epoch in range(2):
    train_loss, train_acc = run_epoch(train_loader, optimizer)
    val_loss, val_acc = run_epoch(val_loader)
    finetune_history.append(val_acc)
    print(f"[Fine-tuned] Epoch {epoch+1}: train acc={train_acc:.2f}%, "
          f"val acc={val_acc:.2f}%")

test_loss, test_acc = run_epoch(test_loader)
print(f"Test accuracy after fine-tuning: {test_acc:.2f}%")

plt.figure()
plt.plot([1, 2], frozen_history, marker="o", label="Frozen feature extractor")
plt.plot([1, 2], finetune_history, marker="o", label="Partial fine-tuning")
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy (%)")
plt.title("Frozen vs Partial Fine-tuning")
plt.legend()
plt.tight_layout()
plt.savefig("ce2_transfer_learning_comparison.png")
plt.show()

# ------------------------------------------------------------
# 6. Visualize feature maps from the first convolution
# ------------------------------------------------------------
model.eval()
sample_images, sample_labels = next(iter(test_loader))
sample = sample_images[:1].to(DEVICE)
feature_maps = {}

def save_feature_map(module, inputs, output):
    feature_maps["conv1"] = output.detach().cpu()

hook = model.conv1.register_forward_hook(save_feature_map)
with torch.no_grad():
    _ = model(sample)
hook.remove()

maps = feature_maps["conv1"][0]
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(maps[i], cmap="viridis")
    ax.set_title(f"Feature map {i+1}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("ce2_feature_maps.png")
plt.show()

# ------------------------------------------------------------
# 7. Grad-CAM for ResNet18 layer4
# ------------------------------------------------------------
activations = None
gradients = None

def forward_hook(module, inputs, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

forward_handle = model.layer4.register_forward_hook(forward_hook)
backward_handle = model.layer4.register_full_backward_hook(backward_hook)

model.zero_grad()
output = model(sample)
class_index = output.argmax(dim=1).item()
score = output[0, class_index]
score.backward()

weights_cam = gradients.mean(dim=(2, 3), keepdim=True)
cam = (weights_cam * activations).sum(dim=1, keepdim=True)
cam = torch.relu(cam)
cam = torch.nn.functional.interpolate(
    cam, size=(224, 224), mode="bilinear", align_corners=False
)
cam = cam[0, 0].detach().cpu().numpy()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

forward_handle.remove()
backward_handle.remove()

# Undo ImageNet normalization for display.
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
display_image = (sample[0].detach().cpu() * std + mean).permute(1, 2, 0).numpy()
display_image = np.clip(display_image, 0, 1)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(display_image)
plt.title("Input image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(display_image)
plt.imshow(cam, cmap="jet", alpha=0.45)
plt.title(f"Grad-CAM (predicted class {class_index})")
plt.axis("off")
plt.tight_layout()
plt.savefig("ce2_gradcam.png")
plt.show()

torch.save(model.state_dict(), "ce2_resnet18_finetuned.pth")
print("Saved model to ce2_resnet18_finetuned.pth")
