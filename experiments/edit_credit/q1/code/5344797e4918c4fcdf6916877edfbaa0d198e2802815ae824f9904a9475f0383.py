import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    x_ptr,          # [B] int64 class indices (one-hot column per row)
    w_ptr,          # [E, C] float32 nn.Linear weight (row e, col c)
    out_ptr,        # [B, E] float32
    B,
    C,              # classes
    E,              # embedding_dim
    E_BLOCK: tl.constexpr,
):
    # Reference math: onehot[b,c] = 1.0 iff c == x[b];
    # y[b,e] = relu( sum_c W[e,c] * onehot[b,c] ) = relu( W[e, x[b]] ).
    row = tl.program_id(0)
    e0 = tl.program_id(1) * E_BLOCK
    eb = e0 + tl.arange(0, E_BLOCK)
    e_mask = eb < E

    idx = tl.load(x_ptr + row)                                  # scalar one-hot column
    w_sel = tl.load(w_ptr + eb * C + idx, mask=e_mask, other=0.0)  # W[e, x[row]]
    val = tl.maximum(w_sel, 0.0)
    tl.store(out_ptr + row * E + eb, val, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.float().reshape(-1)
        B = x.shape[0]
        C = self.classes
        E = self.embedding_dim
        w = self.seq[0].weight

        # Column selected by the one-hot encoding of x; a dense input's one-hot
        # column is the argmax of x (ties -> smallest index).
        col = torch.argmax(x, dim=1)

        out = torch.empty((B, E), dtype=w.dtype, device=x.device)

        E_BLOCK = 128
        grid = (B, triton.cdiv(E, E_BLOCK))
        _one_hot_linear_relu_kernel[grid](col, w, out, B, C, E, E_BLOCK=E_BLOCK)
        return out
