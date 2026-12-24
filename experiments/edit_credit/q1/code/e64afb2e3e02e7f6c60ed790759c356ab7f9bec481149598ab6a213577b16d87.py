import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_mean_bias_kernel(x_ptr, bias_ptr, out_ptr, M, N,
                                  BLOCK: tl.constexpr):
    # One program per output column. For each column, loop over all rows,
    # computing the per-element kl_div(x, relu(x)) value, summing it, then
    # dividing by N (mean reduction) and adding the bias for this column.
    col = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for r0 in range(0, N, BLOCK):
        rows = r0 + tl.arange(0, BLOCK)
        mask = rows < N
        ptrs = x_ptr + rows * M + col
        x = tl.load(ptrs, mask=mask, other=1.0).to(tl.float32)
        y = tl.maximum(x, 0.0)  # relu(x)
        # F.kl_div(input=x, target=y) = y * log(y / x) - y + x
        #   == y*log(y) - x*log(x) - y + x   (x > 0)
        # With y = relu(x):
        #   x > 0  ->  x*log(x)
        #   x <= 0 ->  -x   (since y = 0, so -y + x = x)
        xlogx = tl.where(x > 0.0, x * tl.log(x), -x)
        val = -xlogx - y + x
        val = tl.where(mask, val, 0.0)
        acc += tl.sum(val)
    b = tl.load(bias_ptr + col).to(tl.float32)
    out = acc / N + b
    tl.store(out_ptr + col, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        _kl_div_relu_mean_bias_kernel[(M,)](
            x, self.bias, out, M, N,
            BLOCK=triton.next_power_of_2(N), num_warps=4)
        return out
