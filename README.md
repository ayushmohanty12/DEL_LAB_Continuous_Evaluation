# Deep Learning Lab — Continuous Evaluation

Four continuous-evaluation programs based on the assignment briefs.

## Files
1. `CE_1_CIFAR10_CNN.py` — Hugging Face CIFAR-10 loading, NumPy convolution and max pooling, CNN classification, learning curve, confusion matrix and predictions.
2. `CE_2_Residual_CNN_Transfer_Learning.py` — ResNet18 residual network, augmentation, batch normalization, frozen feature extraction vs partial fine-tuning, feature maps and Grad-CAM.
3. `CE_3_AG_News_1D_CNN.py` — AG News multi-kernel 1D CNN, mean-pooled baseline, gated-convolution extension and ablation.
4. `CE_4_RNN_BPTT_MFCC.py` — NumPy RNN, BPTT, numerical gradient check, hidden-state visualization and prepared MFCC spoken-digit classification.

## General setup
Use Python 3.10 or later. Install the dependencies listed at the top of each Python file.

## Important note for Program 4
Place a prepared `mfcc_digits.npz` file beside the Python script. It must contain:
- `X`: shape `(samples, time_steps, MFCC_features)`
- `y`: shape `(samples,)`, labels 0 through 9

The script runs the RNN demonstration and gradient verification even if the MFCC file is not present, but spoken-digit classification requires the prepared dataset.
