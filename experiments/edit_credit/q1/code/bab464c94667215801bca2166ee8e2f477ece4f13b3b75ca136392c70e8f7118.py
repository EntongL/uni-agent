import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, M, C, N):
    pid = tl.program_id(0)
    # Each program handles one (m, n) output element, reducing over C.
    # x layout: [M, C, N]; element (m, c, n) at m*C*N + c*N + n
    m = pid // N
    n = pid % N
    c_offsets = tl.arange(0, 8)
    vals = tl.load(x_ptr + (m * C + c_offsets) * N + n,
                   mask=c_offsets < C, other=0.0)
    # relu
    vals = tl.maximum(vals, 0.0)
    # gelu (exact): x * 0.5 * (1 + erf(x / sqrt(2)))
    vals = vals * 0.5 * (1.0 + tl.math.erf(vals * 0.7071067811865476))
    result = tl.max(vals, axis=0)
    tl.store(out_ptr + m * N + n, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, C, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (M * N,)
        _relu_gelu_max_kernel[grid](x, out, M, C, N)
        return out
