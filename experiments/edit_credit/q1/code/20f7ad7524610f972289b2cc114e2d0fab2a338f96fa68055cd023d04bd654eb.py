import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr,
    out_ptr,
    input_size: tl.constexpr,
    height: tl.constexpr,
    width,
    C: tl.constexpr,
    TILE: tl.constexpr,
):
    # One program handles one (batch, channel, row) plane of width `width`.
    # Reference:
    #   std_x = torch.std(x, dim=1, keepdim=True)  # unbiased=True (Bessel),
    #                                               # reduce over C * height * width
    #   out = torch.addcmul(std_x, std_x, x, value=1)  # = std_x + std_x^2 * x
    # The std for plane (b, c, i) is identical across the C channels and the
    # width column j, so each program reduces over its own C*height*width block.
    pid = tl.program_id(0)
    # pid layout: ((batch * C + c) * height + i)
    c = (pid // (height * width)) % C
    b = pid // (C * height * width)
    i = (pid % (height * width)) // width

    plane = b * (C * height * width) + c * (height * width) + i * width
    offs = tl.arange(0, TILE)
    mask = offs < width

    # Reduce over the C * height * width elements of this std group.
    acc1 = tl.zeros((TILE,), dtype=tl.float64)
    acc2 = tl.zeros((TILE,), dtype=tl.float64)
    for c2 in tl.static_range(C):
        base2 = plane + (c2 - c) * (height * width)
        for h in tl.static_range(height):
            base3 = base2 + h * width
            for k in tl.range(0, width, TILE):
                idx = k + offs
                v = tl.load(x_ptr + base3 + idx, mask=mask & (idx < width), other=0.0)
                vf = v.to(tl.float64)
                acc1 += vf
                acc2 += vf * vf

    n = C * height * width
    mean = tl.sum(acc1) / n
    var = tl.sum(acc2) / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var / (n - 1))  # unbiased (Bessel) std, matches torch.std default

    std32 = std.to(x_ptr.dtype.element_ty)
    scale = std32 * std32

    v0 = tl.load(x_ptr + plane + offs, mask=mask)
    res = std32 + scale * v0
    tl.store(out_ptr + plane + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch_size, input_size, height, width = x.shape
        out = torch.empty_like(x)
        TILE = 1024
        grid = (batch_size * input_size * height,)
        _std_addcmul_kernel[grid](
            x, out, input_size, height, width,
            C=input_size, TILE=TILE,
        )
        return out
