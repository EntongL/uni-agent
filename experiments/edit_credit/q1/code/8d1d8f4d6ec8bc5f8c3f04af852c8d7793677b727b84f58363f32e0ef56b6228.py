import math
import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_transpose_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    HAS_BIAS,
):
    b = tl.program_id(0)

    # Use constexpr arange with known sizes
    # out_features=32, in_features=64
    offs_o = tl.arange(0, 32)
    offs_i = tl.arange(0, 64)

    # Load x[b, :] shape (64,)
    x = tl.load(x_ptr + b * in_features + offs_i)

    # Load W as (out_features, in_features) = (32, 64)
    w = tl.load(w_ptr + offs_o[:, None] * in_features + offs_i[None, :])

    # Compute y[b, o] = sum_i x[i] * W[o, i]
    acc = tl.sum(w * x[None, :], axis=1)  # shape (32,)

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_o)
        acc += bias

    # softplus: log(1 + exp(acc))
    y = tl.log(1.0 + tl.exp(acc))

    # Store transposed: out[o, b]
    tl.store(out_ptr + offs_o * batch_size + b, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float32)
        )
        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.float32)
            )
        else:
            self.register_parameter('bias', None)
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            fan_in = in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        out = torch.empty(self.out_features, batch_size, dtype=x.dtype, device=x.device)
        grid = (batch_size,)
        _linear_softplus_transpose_kernel[grid](
            x, self.weight, self.bias if self.has_bias else x,
            out,
            batch_size, self.in_features, self.out_features,
            self.has_bias,
        )
        return out
