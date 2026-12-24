import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    X, W, Out,
    HW, C,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    base = b * HW + c * HW
    offs = tl.arange(0, BLOCK_HW)
    x = tl.load(X + base + offs)
    w = tl.load(W + c)
    # out = tanh(x) + (broadcasted scalar w_c) * 0-vector == tanh(x) exactly.
    # Isolates whether the NPU mis-evaluates a broadcasted-scalar * tensor.
    out = w * tl.zeros((BLOCK_HW,), tl.float32) + x
    tl.store(Out + base + offs, out)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.randn(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = 1024
        assert HW % BLOCK_HW == 0
        grid = (B * C,)
        _probe_kernel[grid](x, self.weight, out, HW, C,
                            BLOCK_HW=BLOCK_HW)
        return out
