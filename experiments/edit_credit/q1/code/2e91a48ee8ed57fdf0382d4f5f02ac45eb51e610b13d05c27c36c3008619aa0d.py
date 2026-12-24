import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr,          # (B, C, L)
    out_ptr,        # (B, C, Lout)
    B, C, L, Lout,
    KS, STRIDE, PAD, DIL,
    BLOCK_K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C

    lo = pid_l * BLOCK_L
    lmask = (lo + tl.arange(0, BLOCK_L)) < Lout
    offs_l = lo + tl.arange(0, BLOCK_L)

    # valid pooling: x[padded] = x_in[s*stride + d*(k-1) - pad] for d in [0, KS)
    base = (stride * offs_l) - pad + pid_k * dil
    offs_d = tl.arange(0, BLOCK_K)
    kmask = offs_d < KS

    # full 2D mask: l valid & k valid & source index in [0, L)
    idx = base[:, None] + dil * offs_d[None, :]
    valid = (lmask[:, None] & kmask[None, :]
             & (idx >= 0) & (idx < L))

    src_ptrs = x_ptr + (b * C + c) * L + idx
    vals = tl.load(src_ptrs, mask=valid, other=float("-inf"))
    vals = tl.sqrt(vals)

    pooled = tl.max(vals, axis=1)

    out_ptrs = out_ptr + (b * C + c) * Lout + offs_l
    tl.store(out_ptrs, pooled, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        STRIDE = self.stride
        PAD = self.padding
        DIL = self.dilation
        Lout = (L + 2 * PAD - DIL * (KS - 1) - 1) // STRIDE + 1

        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)

        BLOCK_L = 32
        grid = (KS, triton.cdiv(Lout, BLOCK_L), B * C)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, Lout, KS, STRIDE, PAD, DIL,
            BLOCK_K=KS, BLOCK_L=BLOCK_L,
        )
        return out
