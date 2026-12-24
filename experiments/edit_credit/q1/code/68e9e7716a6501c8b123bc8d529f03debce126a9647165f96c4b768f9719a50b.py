import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _transpose_conv1d_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, L, C, P,
                             BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_m = off_m < M
    mask_l = off_l < L
    mask2 = mask_m[:, None] & mask_l[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_L), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        for k in tl.range(0, P):
            src_idx = off_l + k
            valid = mask_l & (src_idx >= 0) & (src_idx < L)
            # x[c, src_idx, m] with row-major strides (L, M): offset = c*L*M + src_idx*M + m
            xv = tl.load(x_ptr + c * L * M + src_idx[None, :] * M + off_m[:, None],
                         mask=valid[None, :], other=0.0)
            wv = tl.load(w_ptr + off_m + c * M * P + k)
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
        L1 = (L + 2 * self.padding - P) // self.stride + 1

        w1 = self.transpose.weight.detach()
        b1 = self.transpose.bias.detach()
        w2 = self.conv1d.weight.detach()
        b2 = self.conv1d.bias.detach()

        # h1[b, m, l] = sum_c sum_k w1[o,c,k] x[c, l+k, b] + b1[o]
        # (x = torch.transpose(x_in, 1, transpose_dim), so x[b, m, l] == x_in[m, l, b])
        h1 = torch.empty((B, M, L1), dtype=x.dtype, device=x.device)
        BM = 32
        BL = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(L1, BL))
        for b in range(B):
            _transpose_conv1d_kernel[grid](
                x, w1, b1, h1[b], M, L, C, P,
                BLOCK_M=BM, BLOCK_L=BL)

        out = F.conv1d(h1, w2, b2, stride=self.stride, padding=self.padding)
        return out
