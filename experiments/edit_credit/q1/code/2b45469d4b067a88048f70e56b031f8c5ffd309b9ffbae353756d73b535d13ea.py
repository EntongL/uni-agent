import math
import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    has_bias,
):
    # out is transposed: out shape (out_features, batch)
    # y = softplus(x @ w^T + b), result stored as y^T
    offs_batch = tl.program_id(0)
    offs_out = tl.program_id(1)
    if offs_batch >= batch or offs_out >= out_features:
        return
    acc = tl.zeros([1], dtype=tl.float32)
    for start in range(0, in_features):
        val = tl.load(x_ptr + offs_batch * in_features + start)
        wval = tl.load(w_ptr + offs_out * in_features + start)
        acc += val * wval
    if has_bias:
        acc += tl.load(b_ptr + offs_out)
    # softplus
    res = tl.log(1.0 + tl.exp(acc))
    tl.store(out_ptr + offs_out * batch + offs_batch, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float32))
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        else:
            self.register_parameter('bias', None)
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            bound = 1.0 / math.sqrt(in_features)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty(self.out_features, batch, dtype=x.dtype, device=x.device)
        grid = (batch, self.out_features)
        _linear_softplus_kernel[grid](
            x, self.weight, self.bias if self.has_bias else x, out,
            batch, self.in_features, self.out_features,
            self.has_bias,
            num_warps=1,
        )
        return out
