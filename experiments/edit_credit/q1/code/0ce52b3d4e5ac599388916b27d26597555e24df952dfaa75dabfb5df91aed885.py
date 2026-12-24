import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr,
                      M, C, K, BM, BK, T):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # 4D contiguous tile of size BM * C * BK, flat-linear contiguous within the
    # per-program window; loop tiles across the whole tensor via tl.num_programs.
    r = tl.arange(0, BK)
    for start in tl.range(pid, T, npg):
        base = start * (BM * C * BK)

        idx = base + tl.arange(0, BM * C * BK)
        # idx -> (i, j, k)  (i over M, j over C, k over K)  row-major contiguous
        k = idx % BK
        ij = idx // BK
        j = ij % C
        i = ij // C

        m_ok = i < M
        c_ok = j < C
        k_ok = k < K
        ok = m_ok & c_ok & k_ok

        x = tl.load(x_ptr + idx, mask=ok, other=0.0)
        e = tl.exp(x)
        w = tl.load(w_ptr + j, mask=ok, other=0.0)
        res = tl.maximum(e, e * w)
        tl.store(out_ptr + idx, res, mask=ok)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        w = self.prelu.weight
        out = torch.empty_like(x)
        N = x.numel()

        C = x.shape[1]
        K = x.shape[-1]
        M = N // (C * K)

        BM = 16
        BK = 8

        T = _ceil_div(N, BM * C * BK)

        _exp_prelu_kernel[(256,)](
            x, w, out, M, C, K, BM, BK, T,
        )
        return out
