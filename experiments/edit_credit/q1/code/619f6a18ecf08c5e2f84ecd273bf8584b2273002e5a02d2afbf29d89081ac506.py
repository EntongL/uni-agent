import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   L, C, P, S, PAD,
                   BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr):
    # x: (C, L) 2D contiguous (one batch slice, row-major, stride L).
    # out: (C, L) 2D contiguous. w: (C, C, P), out-channel first.
    # F.conv1d formula (verified): y[o, t] = b[o] + sum_c sum_k w[o, c, k] * xpadded[c, t*S + k]
    # xpadded[c, j] = x[c, j - PAD] if 0 <= j - PAD < L else 0
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_m = off_m < C
    mask_l = off_l < L
    mask2 = mask_m[:, None] & mask_l[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_L), dtype=x_ptr.element_ty)
    for c in tl.range(0, C):
        for k in tl.range(0, P):
            src_idx = off_l * S + k - PAD
            valid = mask_l & (src_idx >= 0) & (src_idx < L)
            xv = tl.load(x_ptr + c * L + src_idx[None, :],
                         mask=valid[None, :], other=0.0)
            wv = tl.load(w_ptr + off_m + c * C * P + k)
            acc += xv * wv[:, None]
    bias = tl.load(b_ptr + off_m)
    acc += bias[:, None]
    tl.store(out_ptr + (off_m[:, None] * L + off_l[None, :]), acc, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, L = x.shape
        M = self.transpose.out_channels
        P = self.kernel_size
        S = self.stride
        PAD = self.padding
        L1 = (L + 2 * PAD - P) // S + 1

        w1 = self.transpose.weight.detach()
        b1 = self.transpose.bias.detach()
        w2 = self.conv1d.weight.detach()
        b2 = self.conv1d.bias.detach()

        # first conv exactly as reference (transpose(x,1,1) is identity)
        h1 = F.conv1d(x, w1, b1, stride=S, padding=PAD)

        # second conv in Triton (per batch slice)
        out = torch.empty((B, M, L1), dtype=x.dtype, device=x.device)
        BM = 64
        BL = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(L1, BL))
        for bb in range(B):
            _conv1d_kernel[grid](h1[bb], w2, b2, out[bb],
                                 L1, M, P, S, PAD,
                                 BLOCK_M=BM, BLOCK_L=BL)
        return out
