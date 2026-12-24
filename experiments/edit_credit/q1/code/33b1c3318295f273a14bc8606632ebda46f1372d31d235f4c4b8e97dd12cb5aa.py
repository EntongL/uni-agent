import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, K,
                        BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    x_base = X_ptr + row * K
    # reduce max over K dimension in tiles
    m = tl.full((), float('-inf'), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        mask = k_off < K
        vals = tl.load(x_base + k_off, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=0))
    # deg2rad: x * pi / 180
    rad = m * (3.14159265358979323846 / 180.0)
    tl.store(OUT_ptr + row, rad)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(K)
        _max_deg2rad_kernel[(M,)](x, out, M, K, BLOCK_K=BLOCK_K)
        return out
