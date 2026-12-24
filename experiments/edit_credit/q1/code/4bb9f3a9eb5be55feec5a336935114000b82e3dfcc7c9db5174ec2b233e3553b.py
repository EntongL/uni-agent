import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, arg_ptr, B, C, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    vals = tl.load(x_ptr + b * C + offs_c)
    m = tl.max(vals)
    arg = tl.sum(tl.where(vals == m, offs_c.to(tl.int32), 0))
    tl.store(arg_ptr + b, arg)


@triton.jit
def _seq_kernel(arg_ptr, w_ptr, b_ptr, out_ptr,
                B, C, D, BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // D
    d = pid % D
    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)
    c_val = tl.load(arg_ptr + b)
    w = tl.load(w_ptr + offs_d[:, None] * C + offs_c[None, :])
    b_val = tl.load(b_ptr + d)
    contrib = tl.sum(tl.where(offs_c[None, :] == c_val, w, 0.0))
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

        arg = torch.empty((B,), device=x.device, dtype=torch.int32)
        out = torch.empty((B, D), device=x.device, dtype=torch.float32)

        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _argmax_kernel[(B,)](x, arg, B, C, BLOCK_C=BLOCK_C)
        _seq_kernel[(B * D,)](arg, w, b, out, B, C, D,
                              BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
