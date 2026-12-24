import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr,
                         C, HW,
                         BLOCK_C: tl.constexpr):
    # One program per (sample, HW-position). Loads the C-class column,
    # applies tanh, then reduces over C to the argmax class index and
    # writes the C-element one-hot row.
    #   x[n, c, hw]   = x_ptr   + n*C*HW + c*HW + hw
    #   out[n, c, hw] = out_ptr + n*C*HW + c*HW + hw
    n = tl.program_id(0)
    hw = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)

    base = n * C * HW + hw
    v = tl.load(x_ptr + base + c * HW)      # [BLOCK_C]
    v = tl.math.tanh(v)

    # argmax over C with leftmost-index tie-break (matches torch.argmax)
    _, cmax = tl.max(v, axis=0, return_indices=True,
                     return_indices_tie_break_left=True)
    out = tl.where(c == cmax, 1.0, 0.0)
    tl.store(out_ptr + base + c * HW, out)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C, H, W), dtype=torch.float32, device=x.device)
        BC = triton.next_power_of_2(C)
        _tanh_one_hot_kernel[(N, HW)](x, out, C, HW, BLOCK_C=BC)
        return out
