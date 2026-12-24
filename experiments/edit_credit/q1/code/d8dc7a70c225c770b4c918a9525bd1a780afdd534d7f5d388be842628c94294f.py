import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_prod_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    seq_len,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * seq_len + offs)
    mean = tl.sum(x) / seq_len
    xc = x - mean
    var = tl.sum(xc * xc) / seq_len
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs)
    b = tl.load(b_ptr + offs)
    y = xc * rstd * w + b
    # product via log-sum-exp trick (fp32)
    prod = tl.exp(tl.sum(tl.log(y)))
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self._seq_len = normalized_shape[0]

    def forward(self, x):
        seq_len = x.shape[-1]
        eps = self.layer_norm.eps
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(seq_len)
        _layer_norm_prod_kernel[(x.shape[0],)](
            x, w, b, out, seq_len, eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
