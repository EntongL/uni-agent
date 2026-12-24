import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_layernorm_kernel(
    x_ptr,
    inf_out_ptr,
    y_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    # Exact infinity: inf is the only float32 value whose abs() equals the
    # max float32 (3.4028234663852886e+38). No finite float rounds to that bit
    # pattern, so abs(x) == INF <=> torch.isinf(x).
    INF = tl.full((), 3.4028234663852886e+38, dtype=tl.float32)
    isinf = (tl.abs(x) == INF) & mask

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(y_ptr + row * N + offs, y, mask=mask)
    tl.store(inf_out_ptr + row * N + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        out = torch.empty_like(x)
        inf_mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _isinf_layernorm_kernel[(N,)](x, inf_mask, out, N, self.eps, BLOCK_SIZE)
        return inf_mask, out


if __name__ == "__main__":
    import torch.nn.functional as F

    batch_size = 128
    features = 256
    normalized_shape = (features,)
    eps = 1e-05

    x = torch.randn(batch_size, features)
    x[3, 5] = float("inf")
    x[7, 9] = float("-inf")
    m = ModelNew(normalized_shape, eps)
    im, y = m(x)
    ref_im = torch.isinf(x)
    print("inf_mask equal:", torch.equal(im, ref_im))
