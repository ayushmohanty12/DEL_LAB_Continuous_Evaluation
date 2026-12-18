"""
DEL Continuous Evaluation 3
Multi-kernel 1D CNN for AG News text classification, mean-pooled embedding
baseline, a student-designed gated-convolution extension, and ablation.

Install:
pip install torch datasets matplotlib
Run:
python CE_3_AG_News_1D_CNN.py
"""

import re
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ------------------------------------------------------------
# 1. Load AG News and prepare a small reproducible subset
# ------------------------------------------------------------
print("Loading AG News from Hugging Face Datasets...")
data = load_dataset("ag_news")

train_rows = data["train"].shuffle(seed=SEED).select(range(8000))
test_rows = data["test"].shuffle(seed=SEED).select(range(2000))

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

# Build vocabulary from training text only.
word_to_id = {"<pad>": 0, "<unk>": 1}
for row in train_rows:
    for word in tokenize(row["text"]):
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)

MAX_LEN = 100
def encode(text):
    ids = [word_to_id.get(word, 1) for word in tokenize(text)[:MAX_LEN]]
    ids += [0] * (MAX_LEN - len(ids))
    return torch.tensor(ids, dtype=torch.long)

class NewsDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        return encode(row["text"]), int(row["label"])

# Split the training subset into training and validation.
train_part = train_rows.select(range(7000))
val_part = train_rows.select(range(7000, 8000))
train_loader = DataLoader(NewsDataset(train_part), batch_size=64, shuffle=True)
val_loader = DataLoader(NewsDataset(val_part), batch_size=64)
test_loader = DataLoader(NewsDataset(test_rows), batch_size=64)

NUM_CLASSES = 4
VOCAB_SIZE = len(word_to_id)
print("Vocabulary size:", VOCAB_SIZE)
print("Train/validation/test:", len(train_part), len(val_part), len(test_rows))

# ------------------------------------------------------------
# 2. Mean-pooled embedding baseline
# ------------------------------------------------------------
class MeanPoolBaseline(nn.Module):
    def __init__(self, vocab_size, embed_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.classifier = nn.Linear(embed_dim, NUM_CLASSES)

    def forward(self, tokens):
        embedded = self.embedding(tokens)
        mask = (tokens != 0).unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        return self.classifier(pooled)

# ------------------------------------------------------------
# 3. Multi-kernel 1D CNN and gated-convolution extension
# ------------------------------------------------------------
class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, use_gate=False, embed_dim=64):
        super().__init__()
        self.use_gate = use_gate
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, 64, kernel_size=k, padding=k//2)
            for k in (2, 3, 4)
        ])
        self.gates = nn.ModuleList([
            nn.Conv1d(embed_dim, 64, kernel_size=k, padding=k//2)
            for k in (2, 3, 4)
        ]) if use_gate else None
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(64 * 3, NUM_CLASSES)

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)  # batch, embedding, sequence
        pooled_features = []
        for index, conv in enumerate(self.convs):
            feature = torch.relu(conv(x))
            if self.use_gate:
                gate = torch.sigmoid(self.gates[index](x))
                feature = feature * gate
            pooled_features.append(torch.max(feature, dim=2).values)
        combined = torch.cat(pooled_features, dim=1)
        return self.classifier(self.dropout(combined))

# ------------------------------------------------------------
# 4. Training and evaluation
# ------------------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=3, label="model"):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for tokens, labels in train_loader:
            tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tokens), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_acc = evaluate(model, val_loader)
        history.append(val_acc)
        print(f"{label} | epoch {epoch+1}/{epochs} | "
              f"loss={total_loss/len(train_loader):.4f} | "
              f"validation accuracy={val_acc:.2f}%")
    return model, history

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for tokens, labels in loader:
            tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
            predictions = model(tokens).argmax(1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total

# Baseline 1: mean-pooled embeddings.
mean_model, mean_history = train_model(
    MeanPoolBaseline(VOCAB_SIZE), train_loader, val_loader, label="Mean pooling"
)

# Baseline 2: multi-kernel CNN without extension.
cnn_model, cnn_history = train_model(
    MultiKernelCNN(VOCAB_SIZE, use_gate=False),
    train_loader, val_loader, label="Multi-kernel CNN"
)

# Proposed extension: gated convolution.
gated_model, gated_history = train_model(
    MultiKernelCNN(VOCAB_SIZE, use_gate=True),
    train_loader, val_loader, label="Gated multi-kernel CNN"
)

# ------------------------------------------------------------
# 5. Ablation: compare models with and without the extension
# ------------------------------------------------------------
mean_test = evaluate(mean_model, test_loader)
cnn_test = evaluate(cnn_model, test_loader)
gated_test = evaluate(gated_model, test_loader)

print("\nAblation / test comparison")
print(f"Mean-pooled embedding baseline: {mean_test:.2f}%")
print(f"Multi-kernel CNN without gate:  {cnn_test:.2f}%")
print(f"Multi-kernel CNN with gate:     {gated_test:.2f}%")
print("The gated model is the student-designed extension. "
      "The comparison measures its contribution.")

plt.figure()
plt.plot(mean_history, marker="o", label="Mean pooling")
plt.plot(cnn_history, marker="o", label="Multi-kernel CNN")
plt.plot(gated_history, marker="o", label="Gated multi-kernel CNN")
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy (%)")
plt.title("AG News model comparison")
plt.legend()
plt.tight_layout()
plt.savefig("ce3_model_comparison.png")
plt.show()

torch.save(gated_model.state_dict(), "ce3_ag_news_gated_cnn.pth")
print("Saved gated CNN model to ce3_ag_news_gated_cnn.pth")
