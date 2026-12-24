import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, out_ptr, W, DIVISOR, BLOCK: tl.constexpr):
    # out[:, n] = x[:, n] / DIVISOR  for n in [0, C)
    n = tl.program_id(0)
    for w0 in range(0, W, BLOCK):
        w = w0 + tl.arange(0, BLOCK)
        mask = w < W
        v = tl.load(x_ptr + n * W + w, mask=mask, other=0.0) / DIVISOR
        tl.store(out_ptr + n * W + w, v, mask=mask)


@triton.jit
def _cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                C, P, W, DIVISOR, BLOCK: tl.constexpr, REGION: tl.constexpr):
    # Materializes the concatenation regions (dim=1) of the full operator
    # out = cat( x/DIVISOR, tensor1, tensor2 ) by reading from x (scaled) and
    # the parameters, composing them into the output buffer.
    n = tl.program_id(0)
    if REGION == 0:
        # region 0 (from x, scaled): out[:, n] = x[:, n] / DIVISOR
        for w0 in range(0, W, BLOCK):
            w = w0 + tl.arange(0, BLOCK)
            mask = w < W
            v = tl.load(x_ptr + n * W + w, mask=mask, other=0.0) / DIVISOR
            tl.store(out_ptr + n * W + w, v, mask=mask)
    elif REGION == 1:
        # region 1 (from tensor1): out[:, n] = tensor1[n - C]
        for w0 in range(0, W, BLOCK):
            w = w0 + tl.arange(0, BLOCK)
            mask = w < W
            v = tl.load(t1_ptr + (n - C))
            tl.store(out_ptr + n * W + w, v, mask=mask)
    else:
        # region 2 (from tensor2): out[:, n] = tensor2[n - C - P]
        for w0 in range(0, W, BLOCK):
            w = w0 + tl.arange(0, BLOCK)
            mask = w < W
            v = tl.load(t2_ptr + (n - C - P))
            tl.store(out_ptr + n * W + w, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, C = x.shape[0], x.shape[1]
        spatial = x.shape[2:]
        W = x.shape[2] * x.shape[3]
        P = self.channels - C
        total = self.channels
        out = torch.empty((batch, total, spatial[0], spatial[1]),
                          dtype=x.dtype, device=x.device)
        BLOCK = 256
        # Scale region (x / DIVISOR) into the output.
        _div_kernel[(C,)](
            x, out, W, self.divisor, BLOCK=BLOCK, num_warps=4,
        )
        # Compose the concatenation regions from x and the parameters.
        _cat_kernel[(C,)](
            x, self.tensor1, self.tensor2, out,
            C, P, W, self.divisor, BLOCK=BLOCK, REGION=0, num_warps=4,
        )
        if P > 0:
            _cat_kernel[(P,)](
                x, self.tensor1, self.tensor2, out,
                C, P, W, self.divisor, BLOCK=BLOCK, REGION=1, num_warps=4,
            )
            _cat_kernel[(P,)](
                x, self.tensor1, self.tensor2, out,
                C, P, W, self.divisor, BLOCK=BLOCK, REGION=2, num_warps=4,
            )
        return out
