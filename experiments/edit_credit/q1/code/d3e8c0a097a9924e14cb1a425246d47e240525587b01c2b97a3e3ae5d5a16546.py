import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    X_ptr,        # [B, C] one-hot-hot (bf16/fp32) produced by torch one_hot, row-major
    W_ptr,        # [E, C] nn.Linear weight, row-major contiguous, dtype dt
    B_ptr,        # [E] nn.Linear bias, dtype dt
    OUT_ptr,      # [B, E] fp32 output
    C, E,
    BLOCK_E: tl.constexpr,
):
    # one output row per program.  For a one-hot-hot row, Linear+ReLU is the exact
    # row-slice ReLU( W[class_i] + b )  (bf16 Linear row-slice semantics).
    pid = tl.program_id(0)
    # class index = argmax over the one-hot-hot row (single 1 per row)
    c = tl.argmax(X_ptr + pid * C + tl.arange(0, BLOCK_E), axis=0)
    e = tl.arange(0, BLOCK_E)
    mask = e < E
    row = tl.load(W_ptr + c * E + e, mask=mask, other=0.0)
    bias = tl.load(B_ptr + e, mask=mask, other=0.0)
    res = tl.maximum(row + bias, 0.0)
    tl.store(OUT_ptr + pid * E + e, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self._C = classes
        self._E = embedding_dim

    def forward(self, x):
        C = self._C
        E = self._E
        W = self.seq[0].weight          # [E, C] contiguous, dt
        b = self.seq[0].bias            # [E], dt
        dt = W.dtype
        if x.dim() == 1:
            xh = x
        else:
            xh = x.reshape(-1)
        B = xh.shape[0]
        OH = torch.nn.functional.one_hot(xh, num_classes=C).to(dt)   # [B, C]
        out = torch.empty((B, E), dtype=torch.float32, device=x.device)
        BLOCK_E = triton.next_power_of_2(max(E, C))
        _onehot_linear_relu_kernel[(B,)](OH, W, b, out, C, E, BLOCK_E=BLOCK_E)
        return out
