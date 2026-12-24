import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(x_ptr, out_ptr, mask_value,
                                    stride_n, stride_c, stride_h, stride_w,
                                    c, h, w, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (c * h * w)
    rem = pid % (c * h * w)
    cc = rem // (h * w)
    rem2 = rem % (h * w)
    hh = rem2 // w
    ww = rem2 % w
    offs = ww
    base = x_ptr + n * stride_n + cc * stride_c + hh * stride_h
    for off in range(0, w, BLOCK):
        idx = off + offs
        mask = idx < w
        ptr = base + idx * stride_w
        val = tl.load(ptr, mask=mask)
        res = tl.where(val == mask_value, 0.0, val)
        tl.store(out_ptr + n * (c * h * w) + cc * (h * w) + hh * w + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        x = torch.squeeze(x, dim=self.dim)
        shape = x.shape
        n = 1
        for s in shape:
            n = n * s
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        c, h, w = shape
        BLOCK = 256
        grid = (c * h * w,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, self.mask_value,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            c, h, w, BLOCK=BLOCK,
        )
        return out
