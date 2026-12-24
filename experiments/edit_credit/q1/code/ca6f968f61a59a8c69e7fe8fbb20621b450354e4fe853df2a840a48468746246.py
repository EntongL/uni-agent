import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, t_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    xa = tl.abs(x)
    ex = tl.exp(-2.0 * xa)
    num = (1.0 - ex) / (1.0 + ex)
    t = tl.where(x < 0, -num, num)
    tl.store(t_ptr + offs, t.to(t_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_dim1_kernel(t_ptr, y_ptr, N, R, total,
                         NN: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # softmax over dim 1 (size N=NN, stride R) for contiguous [M, N, H, W]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    t = tl.load(t_ptr + offs, mask=mask).to(tl.float32)
    r = (offs // N) % R
    rowbase = (offs // (N * R)) * (N * R) + r * N
    k = tl.arange(0, NN)
    tv = tl.load(t_ptr + rowbase + k)
    mx = tl.max(tv, 0)
    denom = tl.sum(tl.exp(tv - mx), 0)
    y = tl.exp(t - mx) / denom
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            M, N, H, W = x.shape
            R = H * W
            t = torch.empty_like(x)
            total = x.numel()
            _tanh_kernel[(triton.cdiv(total, 4096),)](x, t, total, BLOCK_SIZE=4096)
            _softmax_dim1_kernel[(triton.cdiv(total, 4096),)](t, out, N, R, total,
                                                              NN=N, BLOCK_SIZE=4096)
            return out
        # generic fallback: softmax over dim 1
        return torch.softmax(torch.tanh(x), dim=1)
