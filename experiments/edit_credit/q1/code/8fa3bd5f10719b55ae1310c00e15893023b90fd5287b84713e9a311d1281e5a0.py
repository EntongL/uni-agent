import torch
import triton
import triton.language as tl


@triton.jit
def _fused_hardsigmoid_hardtanh_logsumexp(
    X_ptr, OUT_ptr,
    x_shape1,
    HARDTANH_MIN, HARDTANH_MAX,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < x_shape1
    x = tl.load(X_ptr + row * x_shape1 + cols, mask=mask, other=float('-inf'))
    # hardsigmoid: clamp(x + 3, 0, 6) / 6
    x = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0
    # hardtanh: clamp to [HARDTANH_MIN, HARDTANH_MAX]
    x = tl.maximum(tl.minimum(x, HARDTANH_MAX), HARDTANH_MIN)
    # logsumexp along cols (dim=1)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    tl.store(OUT_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6

    def forward(self, x):
        x = x.contiguous()
        x_shape0, x_shape1 = x.shape
        out = torch.empty((x_shape0,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(x_shape1)
        _fused_hardsigmoid_hardtanh_logsumexp[(x_shape0,)](
            x, out, x_shape1,
            float(self.alpha), float(self.beta),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
