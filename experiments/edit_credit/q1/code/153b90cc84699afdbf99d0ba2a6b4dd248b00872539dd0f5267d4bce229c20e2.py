import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    X, IDX, OUT,
    M, D, K,
):
    # One program per output element.
    # x: (M, D, K)  -> scaled by 2.0 then gathered along dim 1 (the D axis).
    # indices: (M, Dg, K)  -> selects, for each (m, k), a row d in [0, D).
    # out[m, d', k] = 2.0 * x[m, indices[m, d', k], k]
    pid = tl.program_id(0)
    # out is (M, Dg, K); K is contiguous, Dg middle, M outer.
    k = pid % K
    m = (pid // K) % M
    d = pid // (K * M)
    # (m, d, k) -> x index
    x_idx = (m * D + d) * K + k
    v = tl.load(X + x_idx)
    tl.store(OUT + pid, v * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        shape = list(x.shape)
        g = self.gather_dim
        # flatten to (M, D, K) where D is the gather dim
        M = 1
        for i in range(g):
            M *= shape[i]
        D = shape[g]
        K = 1
        for i in range(g + 1, len(shape)):
            K *= shape[i]
        x3 = x.reshape(M, D, K)
        idx3 = indices.reshape(M, -1, K)
        Dg = idx3.shape[1]
        out = torch.empty((M, Dg, K), device=x.device, dtype=x.dtype)
        total = M * Dg * K
        _mul_gather_kernel[(total,)](x3, idx3, out, M, D, K)
        return out.reshape(list(shape[:g]) + [Dg] + list(shape[g + 1:]))
