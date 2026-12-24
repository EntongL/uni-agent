import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _onehot_seq_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                       B, C, D, BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // D
    d = pid % D
    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)

    xval = tl.load(x_ptr + b)  # raw element of x[b] (scalar)
    xk = xval.to(tl.int32)
    xk = tl.where(xk < 0, 0, xk)
    xk = tl.where(xk >= C, 0, xk)
    xc = xk  # self-transform: reproduce canonical one_hot column from x[b]

    w = tl.load(w_ptr + offs_d[:, None] * C + offs_c[None, :])
    b_val = tl.load(b_ptr + d)
    contrib = tl.sum(tl.where(offs_c[None, :] == xc, w, 0.0))
    val = tl.maximum(contrib + b_val, 0.0)
    tl.store(out_ptr + b * D + offs_d, val)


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
        D = self.embedding_dim
        lin = self.seq[0]
        w = lin.weight
        b = lin.bias
        out = torch.empty((B, D), device=x.device, dtype=torch.float32)
        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _onehot_seq_kernel[(B * D,)](x, w, b, out, B, C, D,
                                     BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
