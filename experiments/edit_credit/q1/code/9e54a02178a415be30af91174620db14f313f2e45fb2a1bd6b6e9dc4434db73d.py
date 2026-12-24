import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_row_kernel(X, W1, B1, W2, B2, Out,
                     IN_SIZE, HID, NUM_CLASSES,
                     X_BLK: tl.constexpr, HID_BLK: tl.constexpr):
    row = tl.program_id(0)

    # --- pass 1: y_k = max(0, dot(X[r, :], W1[:, k]) + B1[k]) for k in [0,HID) ---
    k_base = tl.arange(0, HID_BLK)
    k_mask = k_base < HID
    # accumulate the row's y over the IN dim in X_BLK-sized slices (vector outer product)
    acc_y = tl.zeros((HID_BLK,), dtype=tl.float32)
    for j0 in range(0, IN_SIZE, X_BLK):
        j_base = j0 + tl.arange(0, X_BLK)
        j_mask = j_base < IN_SIZE
        xv = tl.load(X + row * IN_SIZE + j_base, mask=j_mask, other=0.0)
        for kk in range(0, HID, HID_BLK):
            k = kk + k_base
            w = tl.load(W1 + k[:, None] * IN_SIZE + j_base[None, :],
                        mask=k_mask[:, None] & j_mask[None, :], other=0.0)
            acc_y += tl.sum(w * xv[None, :], axis=1)
    acc_y += tl.load(B1 + k_base, mask=k_mask, other=0.0)
    y = tl.maximum(acc_y, 0.0)                       # relu
    y_safe = tl.where(k_mask, y, -10000.0)
    e = tl.exp(y_safe - tl.max(y_safe, axis=0))      # softmax over the row
    e = e / tl.sum(e, axis=0)
    z = tl.minimum(e, 1.0)                           # hardtanh (e>=0) -> clamp to <=1

    # --- pass 2: out_c = dot(z, W2[:, c]) + B2[c] for c in [0,NUM_CLASSES) ---
    c_base = tl.arange(0, NUM_CLASSES)
    for c in range(0, NUM_CLASSES):
        s = tl.sum(z * tl.load(W2 + (c) * HID + k_base, mask=k_mask, other=0.0), axis=0)
        out_c = s + tl.load(B2 + c)
        tl.store(Out + row * NUM_CLASSES + c_base, out_c)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M = x.shape[0]
        dev = x.device
        IN_SIZE = self.fc1.in_features
        HID = self.fc1.out_features
        NUM_CLASSES = self.fc2.out_features

        out = torch.empty(M, NUM_CLASSES, device=dev, dtype=torch.float32)
        _fuse_row_kernel[(M,)](x, self.fc1.weight, self.fc1.bias,
                               self.fc2.weight, self.fc2.bias, out,
                               IN_SIZE, HID, NUM_CLASSES,
                               X_BLK=128, HID_BLK=128)
        return out
