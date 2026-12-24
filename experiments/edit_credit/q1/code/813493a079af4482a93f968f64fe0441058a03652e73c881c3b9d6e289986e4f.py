import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(X + row * in_features + offs, mask=mask, other=float("inf"))
    # torch.median with even count returns mean of the two central order
    # statistics: the (n//2 - 1)-th and (n//2)-th smallest values.
    n = in_features
    k1 = n // 2 - 1
    k2 = n // 2
    x1 = tl.sort(x)
    v1 = tl.gather(x1, tl.full((1,), k1, tl.int32))
    v2 = tl.gather(x1, tl.full((1,), k2, tl.int32))
    med = (v1 + v2) * 0.5
    y = tl.math.tanh(med)
    tl.store(Y + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        in_features = x.shape[1]
        y = torch.empty((batch,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(in_features)
        _median_tanh_kernel[(batch,)](x, y, in_features, BLOCK_SIZE=BLOCK_SIZE)
        return y
