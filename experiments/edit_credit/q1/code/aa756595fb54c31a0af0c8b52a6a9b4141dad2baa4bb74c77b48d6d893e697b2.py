import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_K: tl.constexpr,
):
    # Grid: (batch_size, out_features)
    # Each program computes one output element out[n, m]
    m = tl.program_id(0)
    n = tl.program_id(1)

    # result = sum_k x[m, k] * w[n, k] + bias[n]
    offs_k = tl.arange(0, BLOCK_K)
    x_val = tl.load(x_ptr + m * in_features + offs_k)
    w_val = tl.load(w_ptr + n * in_features + offs_k)
    acc = tl.sum(x_val * w_val)

    bias_val = tl.load(b_ptr + n)
    acc += bias_val

    # softplus: log(1 + exp(x))
    result = tl.log(1.0 + tl.exp(acc))

    # Store: out[n, m]
    tl.store(out_ptr + n * batch_size + m, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias if self.linear.bias is not None else weight

        out = torch.empty(out_features, batch_size, dtype=x.dtype, device=x.device)

        BLOCK_K = 64

        grid = (batch_size, out_features)
        _linear_softplus_kernel[grid](
            x, weight, bias, out,
            batch_size, in_features, out_features,
            BLOCK_K=BLOCK_K,
        )
        return out
