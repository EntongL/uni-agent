import torch
import torch.nn as nn
import torch.nn.functional as F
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
    BLOCK_C: tl.constexpr,
):
    # one output row per program.  y[r] = ReLU( ReLU( W[ r ] + b[r] ) . OH_row )
    # which, for a one-hot-hot row, reduces to ReLU( W[class] + b ).
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    emask = e < E
    c = tl.arange(0, BLOCK_C)
    cmask = c < C
    # gather the one-hot-hot input row (BLOCK_C elements, 1 hot)
    oh = tl.load(X_ptr + pid * C + c, mask=cmask, other=0.0)
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for i in tl.static_range(BLOCK_C):
        wi = tl.load(W_ptr + i * E + e, mask=emask, other=0.0)
        oi = tl.where(c == i, oh, 0.0)          # oh[i] if this is index i else 0
        acc += oi.to(tl.float32) * wi.to(tl.float32)
    bias = tl.load(B_ptr + e, mask=emask, other=0.0).to(tl.float32)
    res = tl.maximum(acc + bias, 0.0)
    tl.store(OUT_ptr + pid * E + e, res, mask=emask)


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
        OH = F.one_hot(xh, num_classes=C).to(dt)     # [B, C] one-hot-hot, dt
        out = torch.empty((B, E), dtype=torch.float32, device=x.device)
        BLOCK_E = triton.next_power_of_2(max(E, 16))
        BLOCK_C = triton.next_power_of_2(max(C, 16))
        _onehot_linear_relu_kernel[(B,)](OH, W, b, out, C, E,
                                         BLOCK_E=BLOCK_E, BLOCK_C=BLOCK_C)
        return out
