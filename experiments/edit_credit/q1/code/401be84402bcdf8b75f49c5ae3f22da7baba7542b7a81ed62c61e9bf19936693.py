import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    batch,
    seq,
    eps,
    HAS_AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program normalizes a single full sequence row. The batch dimension
    # is flipped: output row r reads input row (batch-1-r). A fixed grid of
    # programs loops over rows with tl.num_programs(0).
    r0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog
    for r in range(r0, batch, step):
        src = batch - 1 - r
        cols = tl.arange(0, BLOCK)
        cmask = cols < seq
        ptrs = x_ptr + src * seq + cols
        xv = tl.load(ptrs, mask=cmask, other=0.0)
        mean = tl.sum(xv, axis=0) / seq
        xc = xv - mean
        var = tl.sum(xc * xc, axis=0) / seq
        rstd = 1.0 / tl.sqrt(var + eps)
        y = xc * rstd
        if HAS_AFFINE:
            w = tl.load(weight_ptr + cols, mask=cmask, other=1.0)
            b = tl.load(bias_ptr + cols, mask=cmask, other=0.0)
            y = y * w + b
        optrs = out_ptr + r * seq + cols
        tl.store(optrs, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super(ModelNew, self).__init__()
        self.normalize_shape = tuple(normalize_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalize_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalize_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(seq)
        grid = (256,)
        w = self.weight if self.weight is not None else x
        b = self.bias if self.bias is not None else x
        _flip_layernorm_kernel[grid](
            x, w, b, out, batch, seq, self.eps,
            HAS_AFFINE=self.elementwise_affine, BLOCK=BLOCK,
        )
        return out
