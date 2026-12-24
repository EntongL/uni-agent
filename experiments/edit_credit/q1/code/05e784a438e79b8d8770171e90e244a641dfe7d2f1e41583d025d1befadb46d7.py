import torch
import triton
import triton.language as tl


@triton.jit
def _test_kernel(X, Out, BLOCK: tl.constexpr):
    # Test: just return tanh of the mean of each row
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    data = tl.load(X + row * BLOCK + cols)
    mean_val = tl.sum(data) / BLOCK
    result = (tl.exp(2.0 * mean_val) - 1.0) / (tl.exp(2.0 * mean_val) + 1.0)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        _test_kernel[(x.shape[0],)](x, out, BLOCK=n)
        return out
