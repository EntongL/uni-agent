import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_maximum_kernel(x_ptr, o_ptr, SF, P, R, M, K, BM: tl.constexpr, BN: tl.constexpr):
    pr = tl.program_id(0)
    rr = tl.program_id(1)
    kb = tl.program_id(2)
    off = pr * R
    i = rr * K + tl.arange(0, BM)[:, None]
    j = kb * BN + tl.arange(0, BN)[None, :]
    msk = (j < M)
    x = tl.load(x_ptr + off + i * M + j, mask=msk, other=0.0)
    tri = i <= j
    res = tl.where(tri, x, tl.maximum(x, 0.0))
    res = res * SF
    tl.store(o_ptr + off + i * M + j, res, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self._in_channels = int(in_channels)

    def forward(self, x):
        x = x.contiguous()
        x2 = x.view(-1, x.shape[-1])
        R = int(x2.shape[0])
        M = int(x2.shape[1])
        P = int(x2.numel() // (R * M))
        N = M
        K = triton.next_power_of_2(N)
        BM = 64
        BN = 64
        rrN = triton.cdiv(K, BM)
        kbN = triton.cdiv(N, BN)
        out2 = torch.empty_like(x2)
        _tril_maximum_kernel[(P, rrN, kbN)](
            x2, out2, self.scaling_factor, P, R, M, K,
            BM=BM, BN=BN,
        )
        return out2.view_as(x)
