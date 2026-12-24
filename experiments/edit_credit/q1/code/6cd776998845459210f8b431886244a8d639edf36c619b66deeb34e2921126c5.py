import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(x_ptr, out_ptr, threshold,
                     K, L, KOFF, LOFF,
                     BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_kl = tl.program_id(1)
    pid_k = pid_kl // KOFF
    pid_l = pid_kl % KOFF

    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    kmask = k < K
    lmask = l < L
    mask2d = kmask[:, None] & lmask[None, :]

    # out[i, c, r, s] = gt(x[i, c, s, K-1-r], threshold)
    src_l = k
    src_k = (K - 1) - l
    offs = (pid_bc * K + src_l[:, None]) * L + src_k[None, :]
    x = tl.load(x_ptr + offs, mask=mask2d, other=float('-inf'))
    res = x > threshold
    res = tl.where(mask2d, res, False)

    ooffs = (pid_bc * K + k[:, None]) * L + l[None, :]
    tl.store(out_ptr + ooffs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        B, C, K, L = x.shape
        BK, BL = 4, 4
        KOFF = (K + BK - 1) // BK
        LOFF = (L + BL - 1) // BL
        out = torch.empty((B, C, K, L), dtype=torch.bool, device=x.device)
        _gt_rot90_kernel[(B * C, KOFF * LOFF)](x, out, threshold, K, L, KOFF, LOFF,
                                               BLOCK_K=BK, BLOCK_L=BL)
        return out
