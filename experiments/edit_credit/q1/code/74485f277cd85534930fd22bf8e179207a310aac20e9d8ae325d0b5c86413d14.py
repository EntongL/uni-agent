import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, OUT, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * BLOCK_SIZE + offs).to(tl.float32)
    w = tl.load(W + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)

    mean = tl.sum(x) / BLOCK_SIZE
    xc = x - mean
    var = tl.sum(xc * xc) / BLOCK_SIZE
    rstd = 1.0 / tl.sqrt(var + eps)

    xn = xc * rstd
    y = xn * w + b

    # Row product via log-sum-exp to avoid a 128-deep multiply tree.
    sgn = tl.sign(y)
    logabs = tl.log(tl.abs(y))
    neg = tl.where(sgn < 0, 1.0, 0.0)
    neg_count = tl.sum(neg)
    prod_val = tl.exp(tl.sum(logabs))
    prod_row = tl.where((neg_count % 2) > 0, -prod_val, prod_val)

    tl.store(OUT + row, prod_row)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.n = int(normalized_shape[0])
        else:
            self.n = int(normalized_shape)
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(self.n))
        self.register_buffer("bias", torch.zeros(self.n))
        self._block_size = triton.next_power_of_2(self.n)

    def forward(self, x):
        B = x.shape[0]
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _ln_prod_kernel[(B,)](x, self.weight, self.bias, out, self.eps,
                              BLOCK_SIZE=self._block_size)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    seq_len = 128
    batch_size = 64
    m = ModelNew((seq_len,))
    ref = nn.LayerNorm((seq_len,))
    with torch.no_grad():
        m.weight.copy_(ref.weight)
        m.bias.copy_(ref.bias)
    x = torch.randn(batch_size, seq_len)
    ref_out = torch.prod(ref(x), dim=1, keepdim=True)
    new_out = m(x)
    print("max abs err:", (ref_out - new_out).abs().max().item())
    print("allclose:", torch.allclose(ref_out, new_out, atol=1e-3, rtol=1e-3))
