import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(x_ptr, out_ptr, threshold,
                     B, C, K, L, KOFF,
                     BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_kl = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C
    pid_k = pid_kl // KOFF
    pid_l = pid_kl % KOFF

    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    kmask = k < K
    lmask = l < L

    # output element [b, c, k, l] = mask[b, L-1-k, c, l]
    src_k = (L - 1) - k

    offs = (pid_bc * K + src_k[:, None]) * L + l[None, :]
    mask2d = kmask[:, None] & lmask[None, :]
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
        shape = x.shape
        B, C, K, L = shape

        out = torch.empty_like(x, dtype=torch.bool)

        BK = 4
        BL = 4
        KOFF = (K + BK - 1) // BK
        LOFF = (L + BL - 1) // BL
        grid = (B * C, KOFF * LOFF)
        _gt_rot90_kernel[grid](x, out, threshold, B, C, K, L, KOFF,
                               BLOCK_K=BK, BLOCK_L=BL)
        return out
