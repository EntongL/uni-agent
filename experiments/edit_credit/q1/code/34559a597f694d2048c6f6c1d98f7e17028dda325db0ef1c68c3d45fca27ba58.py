import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   Cin, L, Cout, P, S, PAD,
                   BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr):
    # One batch slice. x: (Cin, L) row-major (stride L). w: (Cout, Cin, P) out-channel first.
    # F.conv1d (== nn.Conv1d) formula, verified:
    #   y[o, t] = b[o] + sum_c sum_k w[o, c, k] * xpadded[c, t*S + k]
    # xpadded[c, j] = x[c, j - PAD] if 0 <= j - PAD < L else 0
    Lout = (L + 2 * PAD - P) // S + 1
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_m = off_m < Cout
    mask_l = off_l < Lout
    mask2 = mask_m[:, None] & mask_l[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_L), dtype=tl.float32)
    for c in tl.range(0, Cin):
        for k in tl.range(0, P):
            src_idx = off_l * S + k - PAD
            valid = mask_l & (src_idx >= 0) & (src_idx < L)
            xv = tl.load(x_ptr + c * L + src_idx[None, :],
                         mask=valid[None, :], other=0.0)
            wv = tl.load(w_ptr + off_m * Cin * P + c * P + k)
            acc += xv * wv[:, None]
    bias = tl.load(b_ptr + off_m)
    acc += bias[:, None]
    tl.store(out_ptr + (off_m[:, None] * Lout + off_l[None, :]), acc, mask=mask2)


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

        h1 = torch.empty((B, M, L1), dtype=x.dtype, device=x.device)
        out = torch.empty((B, M, L1), dtype=x.dtype, device=x.device)

        BM1 = 64
        BL1 = 32
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(L1, BL1))
        BM2 = 64
        BL2 = 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(L1, BL2))

        for bb in range(B):
            _conv1d_kernel[grid1](x[bb], w1, b1, h1[bb],
                                  C, L, M, P, S, PAD,
                                  BLOCK_M=BM1, BLOCK_L=BL1)
            _conv1d_kernel[grid2](h1[bb], w2, b2, out[bb],
                                  M, L1, M, P, S, PAD,
                                  BLOCK_M=BM2, BLOCK_L=BL2)
        return out
