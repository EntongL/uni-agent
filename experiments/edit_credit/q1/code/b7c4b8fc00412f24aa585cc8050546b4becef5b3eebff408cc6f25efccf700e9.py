import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(x_ptr, y_ptr, out_logical_ptr, out_pow_ptr,
                             in_features, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    logical = tl.logical_and(x > 0, y < in_features).to(tl.float32)
    tl.store(out_logical_ptr + offs, logical, mask=mask)
    pow_out = tl.math.pow(x, 2) + tl.math.pow(y, 2)
    tl.store(out_pow_ptr + offs, pow_out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out_logical = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        out_pow = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _pow_logical_and_kernel[grid](
            x, y, out_logical, out_pow,
            self.in_features, N, BLOCK=BLOCK,
        )
        return out_logical, out_pow
