import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    x_ptr,          # [B] int64 class indices
    w_ptr,          # [E, C] float32 nn.Linear weight (row e, col c)
    b_ptr,          # [E] float32 nn.Linear bias
    out_ptr,        # [B, E] float32
    B,
    C,              # classes
    E,              # embedding_dim
    E_BLOCK: tl.constexpr,
):
    # Full operator, exactly as the reference computes it:
    #   oh = F.one_hot(x, C)            # oh[b, c] = 1.0 iff c == x[b]
    #   y  = ReLU( oh.float() @ W^T + b )
    # one-hot is a single-hot vector, so oh[b] @ W^T is a column gather and the
    # bias adds on top:  y[b, e] = relu( W[e, x[b]] + b[e] ).
    # The Triton kernel performs the gather + bias + ReLU on the shared Linear
    # parameters, keeping the operator computation in Triton.
    row = tl.program_id(0)
    e0 = tl.program_id(1) * E_BLOCK
    eb = e0 + tl.arange(0, E_BLOCK)
    e_mask = eb < E

    idx = tl.load(x_ptr + row)                                  # scalar one-hot column
    w_sel = tl.load(w_ptr + eb * C + idx, mask=e_mask, other=0.0)  # W[e, x[row]]
    bias = tl.load(b_ptr + eb, mask=e_mask, other=0.0)          # b[e]
    val = tl.maximum(w_sel + bias, 0.0)
    tl.store(out_ptr + row * E + eb, val, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.reshape(-1)
        B = x.shape[0]
        C = self.classes
        E = self.embedding_dim
        w = self.seq[0].weight
        b = self.seq[0].bias
        out = torch.empty((B, E), dtype=w.dtype, device=x.device)

        E_BLOCK = 128
        grid = (B, triton.cdiv(E, E_BLOCK))
        _one_hot_linear_relu_kernel[grid](x, w, b, out, B, C, E, E_BLOCK=E_BLOCK)
        return out
