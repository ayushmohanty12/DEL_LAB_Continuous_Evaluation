"""
DEL Continuous Evaluation 4
A simple NumPy RNN, backpropagation through time (BPTT), numerical gradient
verification, hidden-state visualization, and spoken-digit classification
from prepared MFCC sequences.

Install:
pip install numpy matplotlib

Prepare a file named mfcc_digits.npz in the same folder. It must contain:
    X : float array shaped (number_of_samples, time_steps, number_of_MFCC_features)
    y : integer labels 0..9, shaped (number_of_samples,)

The MFCC sequences should be prepared beforehand (for example, 13 MFCC
coefficients per frame). This program does not invent or fabricate audio data.
Run:
python CE_4_RNN_BPTT_MFCC.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ------------------------------------------------------------
# 1. RNN forward pass
# ------------------------------------------------------------
class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.hidden_size = hidden_size
        scale = 0.1
        self.Wxh = np.random.randn(input_size, hidden_size) * scale
        self.Whh = np.random.randn(hidden_size, hidden_size) * scale
        self.Why = np.random.randn(hidden_size, output_size) * scale
        self.bh = np.zeros((1, hidden_size))
        self.by = np.zeros((1, output_size))

    def softmax(self, x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, sequence):
        hidden = np.zeros((1, self.hidden_size))
        states = [hidden]
        for time_step in range(sequence.shape[0]):
            x_t = sequence[time_step:time_step+1]
            hidden = np.tanh(x_t @ self.Wxh + hidden @ self.Whh + self.bh)
            states.append(hidden)
        logits = hidden @ self.Why + self.by
        probabilities = self.softmax(logits)
        return probabilities, states

    def loss_and_gradients(self, sequence, label):
        probabilities, states = self.forward(sequence)
        loss = -np.log(probabilities[0, label] + 1e-12)

        dWhy = states[-1].T @ probabilities
        dby = probabilities.copy()
        dh = probabilities @ self.Why.T

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh = np.zeros_like(self.bh)

        # Backpropagation Through Time: move backwards over all time steps.
        for t in reversed(range(sequence.shape[0])):
            h = states[t+1]
            h_prev = states[t]
            dtanh = dh * (1 - h*h)
            x_t = sequence[t:t+1]
            dWxh += x_t.T @ dtanh
            dWhh += h_prev.T @ dtanh
            dbh += dtanh
            dh = dtanh @ self.Whh.T

        gradients = {
            "Wxh": dWxh, "Whh": dWhh, "Why": dWhy,
            "bh": dbh, "by": dby
        }
        return loss, gradients, states, probabilities

    def predict(self, sequence):
        probabilities, states = self.forward(sequence)
        return int(np.argmax(probabilities)), states, probabilities

    def train_one(self, sequence, label, learning_rate=0.01):
        loss, gradients, states, probabilities = self.loss_and_gradients(sequence, label)
        # Gradient clipping helps prevent exploding gradients.
        for name, gradient in gradients.items():
            np.clip(gradient, -5, 5, out=gradient)
        self.Wxh -= learning_rate * gradients["Wxh"]
        self.Whh -= learning_rate * gradients["Whh"]
        self.Why -= learning_rate * gradients["Why"]
        self.bh -= learning_rate * gradients["bh"]
        self.by -= learning_rate * gradients["by"]
        return loss

# ------------------------------------------------------------
# 2. Verify one gradient numerically using finite differences
# ------------------------------------------------------------
def numerical_gradient_check():
    rnn = SimpleRNN(input_size=3, hidden_size=4, output_size=2)
    sequence = np.random.randn(3, 3)
    label = 1
    loss, gradients, _, _ = rnn.loss_and_gradients(sequence, label)

    epsilon = 1e-5
    index = (0, 0)
    original = rnn.Wxh[index]

    rnn.Wxh[index] = original + epsilon
    plus_loss = rnn.loss_and_gradients(sequence, label)[0]
    rnn.Wxh[index] = original - epsilon
    minus_loss = rnn.loss_and_gradients(sequence, label)[0]
    rnn.Wxh[index] = original

    numerical = (plus_loss - minus_loss) / (2 * epsilon)
    analytical = gradients["Wxh"][index]
    difference = abs(numerical - analytical)
    print("\nGradient verification")
    print("Analytical gradient:", analytical)
    print("Numerical gradient: ", numerical)
    print("Absolute difference:", difference)
    print("Small difference indicates the BPTT gradient is correct.")

numerical_gradient_check()

# ------------------------------------------------------------
# 3. Visualize hidden-state evolution on a sample sequence
# ------------------------------------------------------------
demo_rnn = SimpleRNN(input_size=13, hidden_size=16, output_size=10)
demo_sequence = np.random.randn(25, 13)
_, demo_states = demo_rnn.forward(demo_sequence)
hidden_matrix = np.vstack(demo_states)

plt.figure(figsize=(10, 5))
plt.imshow(hidden_matrix.T, aspect="auto", cmap="viridis")
plt.xlabel("Time step")
plt.ylabel("Hidden unit")
plt.title("RNN hidden-state evolution (demonstration sequence)")
plt.colorbar(label="Activation")
plt.tight_layout()
plt.savefig("ce4_hidden_state_evolution.png")
plt.show()

# ------------------------------------------------------------
# 4. Load prepared MFCC sequences and classify spoken digits
# ------------------------------------------------------------
DATA_FILE = "mfcc_digits.npz"

if not os.path.exists(DATA_FILE):
    print(f"\n'{DATA_FILE}' was not found.")
    print("The RNN and gradient-check demonstrations ran successfully.")
    print("To run spoken-digit classification, add the prepared MFCC .npz file.")
    print("Required arrays: X (samples, time_steps, MFCC_features), y (samples,).")
else:
    saved = np.load(DATA_FILE)
    X = saved["X"].astype(np.float64)
    y = saved["y"].astype(int)

    if X.ndim != 3 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Expected X as 3-D (samples,time,features) and y as 1-D labels.")
    if np.min(y) < 0 or np.max(y) > 9:
        raise ValueError("Labels must be digit classes 0 through 9.")

    # Normalize features using training-set statistics only.
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    rnn = SimpleRNN(input_size=X.shape[2], hidden_size=32, output_size=10)
    EPOCHS = 10
    losses = []

    for epoch in range(EPOCHS):
        order = np.random.permutation(len(X_train))
        epoch_loss = 0
        for index in order:
            epoch_loss += rnn.train_one(X_train[index], y_train[index], learning_rate=0.01)
        average_loss = epoch_loss / len(X_train)
        losses.append(average_loss)

        correct = 0
        for sequence, label in zip(X_test, y_test):
            prediction, _, _ = rnn.predict(sequence)
            correct += prediction == label
        accuracy = 100 * correct / len(y_test)
        print(f"Epoch {epoch+1}/{EPOCHS}: loss={average_loss:.4f}, "
              f"test accuracy={accuracy:.2f}%")

    plt.figure()
    plt.plot(losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average training loss")
    plt.title("RNN training loss on MFCC spoken digits")
    plt.tight_layout()
    plt.savefig("ce4_mfcc_training_loss.png")
    plt.show()

    # Visualize hidden-state evolution for one real MFCC example.
    _, states, _ = rnn.predict(X_test[0])
    real_hidden = np.vstack(states)
    plt.figure(figsize=(10, 5))
    plt.imshow(real_hidden.T, aspect="auto", cmap="viridis")
    plt.xlabel("Time step")
    plt.ylabel("Hidden unit")
    plt.title(f"Hidden-state evolution for spoken digit {y_test[0]}")
    plt.colorbar(label="Activation")
    plt.tight_layout()
    plt.savefig("ce4_real_mfcc_hidden_states.png")
    plt.show()

    print("Spoken-digit MFCC classification completed.")
