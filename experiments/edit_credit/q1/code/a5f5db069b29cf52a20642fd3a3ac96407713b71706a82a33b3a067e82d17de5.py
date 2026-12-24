import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    x_ptr,          # [B] long class indices
    w_ptr,          # [E, C] float32 nn.Linear weight
    b_ptr,          # [E] float32 nn.Linear bias
    out_ptr,        # [B, E] float32
    B,
    C,              # classes
    E,              # embedding_dim
    E_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    e0 = tl.program_id(1) * E_BLOCK
    eb = e0 + tl.arange(0, E_BLOCK)
    e_mask = eb < E

    idx = tl.load(x_ptr + row)            # scalar class index
    w_row = tl.load(w_ptr + idx * E + eb, mask=e_mask, other=0.0)  # [E_BLOCK]
    bias = tl.load(b_ptr + eb, mask=e_mask, other=0.0)             # [E_BLOCK]
    val = tl.maximum(w_row + bias, 0.0)
    tl.store(out_ptr + row * E + eb, val, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.long()
        B = x.shape[0]
        C = self.classes
        E = self.embedding_dim
        w = self.seq[0].weight
        b = self.seq[0].bias

        out = torch.empty((B, E), dtype=w.dtype, device=x.device)

        E_BLOCK = 128
        grid = (B, triton.cdiv(E, E_BLOCK))
        _one_hot_linear_relu_kernel[grid](
            x, w, b, out, B, C, E, E_BLOCK=E_BLOCK
        )
        return out
