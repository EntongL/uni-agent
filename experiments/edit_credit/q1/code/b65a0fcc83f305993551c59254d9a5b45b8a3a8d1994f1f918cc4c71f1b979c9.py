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
    # One program handles a contiguous chunk of flattened rows. Each row is
    # a full sequence of length `seq` that is normalized independently. The
    # batch dimension is flipped: output row r reads input row (batch-1-r).
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for r0 in range(base, batch, step):
        r = r0 + tl.arange(0, BLOCK)
        rmask = r < batch
        src = batch - 1 - r
        cols = tl.arange(0, BLOCK)
        cmask = cols < seq
        mask = rmask[:, None] & cmask[None, :]
        ptrs = x_ptr + src[:, None] * seq + cols[None, :]
        xv = tl.load(ptrs, mask=mask, other=0.0)
        mean = tl.sum(xv, axis=1) / seq
        xc = xv - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / seq
        rstd = 1.0 / tl.sqrt(var + eps)
        y = xc * rstd[:, None]
        if HAS_AFFINE:
            w = tl.load(weight_ptr + cols, mask=cmask, other=1.0)
            b = tl.load(bias_ptr + cols, mask=cmask, other=0.0)
            y = y * w[None, :] + b[None, :]
        optrs = out_ptr + r[:, None] * seq + cols[None, :]
        tl.store(optrs, y, mask=mask)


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
        BLOCK = 128
        grid = (256,)
        w = self.weight if self.weight is not None else x
        b = self.bias if self.bias is not None else x
        _flip_layernorm_kernel[grid](
            x, w, b, out, batch, seq, self.eps,
            HAS_AFFINE=self.elementwise_affine, BLOCK=BLOCK,
        )
        return out
