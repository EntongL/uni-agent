import torch
import triton
import triton.language as tl


@triton.jit
def _probe_tanh_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    # Probe: per-row tanh of a single (first) element. Isolates dtype / harness
    # behavior from the median reduction. If this passes, the reduction is the bug.
    row = tl.program_id(0)
    x = tl.load(X + row * N).to(tl.float32)
    y = tl.math.tanh(x)
    tl.store(Y + row, y.to(Y.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        _probe_tanh_kernel[(B,)](x, out, N, BLOCK_N=triton.next_power_of_2(N))
        return out
