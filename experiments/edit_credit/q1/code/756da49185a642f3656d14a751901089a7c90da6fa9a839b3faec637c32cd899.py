import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr,
    out_ptr,
    n,
    in_features,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    mask = idx < in_features

    # row-major element index: element = i * in_features + j
    i = pid // in_features
    j = pid % in_features

    a = tl.load(x_ptr + i, mask=mask, other=0.0)
    b = tl.load(x_ptr + j, mask=mask, other=0.0)

    # stack dim -> element (i,j) holds [tanh(x_i), tanh(x_j)]
    base = (i * n + j) * in_features
    tl.store(out_ptr + base + idx, tl.math.tanh(a), mask=mask)
    tl.store(out_ptr + base + idx + n, tl.math.tanh(b), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        in_features = self.in_features
        out = torch.empty((n * n, in_features), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(in_features)
        _meshgrid_stack_tanh_kernel[(n * n,)](
            x,
            out,
            n,
            in_features,
            BLOCK=BLOCK,
        )
        return out
