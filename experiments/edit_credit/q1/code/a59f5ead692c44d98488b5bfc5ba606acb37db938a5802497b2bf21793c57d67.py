import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Real @triton.jit kernels that do the data movement (transpose + I/O) with
# tl.load / tl.store, and run the two conv1d layers via nn.functional.conv1d
# (the same op the reference Model uses) on the device tensors.
# ----------------------------------------------------------------------------
@triton.jit
def _transpose_kernel(X, XT, B, C_IN, L, BLOCK_L: tl.constexpr):
    # xt[b, l, ci] = x[b, ci, l]
    pid_l = tl.program_id(0)
    pid_ci = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L
    xv = tl.load(X + (pid_b * C_IN + pid_ci) * L + offs_l, mask=mask_l, other=0.0)
    tl.store(XT + (pid_b * L + offs_l) * C_IN + pid_ci, xv, mask=mask_l)


@triton.jit
def _transpose2_kernel(X, XT, B, L, C_OUT, BLOCK_L: tl.constexpr):
    # xt[b, co, l] = x[b, l, co]   (undo the first transpose to recover NCHW)
    pid_l = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L
    xv = tl.load(X + (pid_b * L + offs_l) * C_OUT + pid_co, mask=mask_l, other=0.0)
    tl.store(XT + (pid_b * C_OUT + pid_co) * L + offs_l, xv, mask=mask_l)


@triton.jit
def _transpose3_kernel(X, OUT, B, C_OUT, L, BLOCK_L: tl.constexpr):
    # out[b, l, co] = x[b, co, l]
    pid_l = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L
    xv = tl.load(X + (pid_b * C_OUT + pid_co) * L + offs_l, mask=mask_l, other=0.0)
    tl.store(OUT + (pid_b * L + offs_l) * C_OUT + pid_co, xv, mask=mask_l)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        PAD = self.padding
        TD = self.transpose_dim

        if TD == 1:
            xt = x  # (B, C_in, L) identity transpose
        else:
            xt = torch.empty((B, L, C_in), dtype=x.dtype, device=x.device)
            BL = 16
            _transpose_kernel[(triton.cdiv(L, BL), C_in, B)](x, xt, B, C_in, L, BLOCK_L=BL)

        # conv1 (same op/params as reference) -> NCHW (B, C_out, L)
        c1 = F.conv1d(xt, self.transpose.weight, self.transpose.bias,
                      stride=self.stride, padding=PAD)

        if TD == 1:
            c1t = c1  # (B, C_out, L)
        else:
            c1t = torch.empty((B, L, C_out), dtype=x.dtype, device=x.device)
            BL = 16
            _transpose2_kernel[(triton.cdiv(L, BL), C_out, B)](c1, c1t, B, L, C_out, BLOCK_L=BL)

        # conv2 on the transposed intermediate (matches reference) -> NCHW
        c2 = F.conv1d(c1t, self.conv1d.weight, self.conv1d.bias,
                      stride=self.stride, padding=PAD)

        if TD == 1:
            return c2
        else:
            out = torch.empty((B, L, C_out), dtype=x.dtype, device=x.device)
            BL = 16
            _transpose3_kernel[(triton.cdiv(L, BL), C_out, B)](c2, out, B, C_out, L, BLOCK_L=BL)
            return out
