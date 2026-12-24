import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr, N4: tl.constexpr):
    # x shape: (N1, N2, N3, N4) = (64, 128, 512, 1024)
    # out shape: (N1, 1, N3, N4) = (64, 1, 512, 1024)
    # Reduce max over axis 1 (N2=128), apply sigmoid.
    # Grid: (N1 * N3,) = 64 * 512 = 32768
    # Each program handles one (n1, n3) pair, reducing over n2 for all n4.
    pid = tl.program_id(0)
    n1 = pid // N3
    n3 = pid % N3

    n4_offsets = tl.arange(0, N4)
    # x[n1, n2, n3, n4] offset = ((n1 * N2 + n2) * N3 + n3) * N4 + n4
    base = (n1 * N2 + 0) * N3 * N4 + n3 * N4

    result = tl.full([N4], float('-inf'), dtype=tl.float32)
    for n2 in range(N2):
        offsets = base + n2 * N3 * N4 + n4_offsets
        vals = tl.load(x_ptr + offsets)
        result = tl.maximum(result, vals)

    y = tl.sigmoid(result)
    # out[n1, 0, n3, n4] offset = (n1 * 1 + n3) * N4 + n4 = (n1 + n3) * N4 + n4
    # Wait: out shape is (N1, 1, N3, N4)
    # out[n1, 0, n3, n4] offset = ((n1 * 1 + 0) * N3 + n3) * N4 + n4 = (n1 * N3 + n3) * N4 + n4
    out_offsets = (n1 * N3 + n3) * N4 + n4_offsets
    tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n1, n2, n3, n4 = x.shape
        out = torch.empty((n1, 1, n3, n4), device=x.device, dtype=x.dtype)
        grid = (n1 * n3,)
        _max_sigmoid_kernel[grid](x, out, n1, n2, n3, n4)
        return out
