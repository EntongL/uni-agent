import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_where_masked_select_kernel(
    x_ptr,
    dummy_ptr,
    out_ptr,
    count_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    dummy = tl.load(dummy_ptr + offs, mask=mask, other=0.0)
    y = tl.exp(x - 1.0) - 1.0
    keep = (dummy > 0) & mask
    idx = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.store(out_ptr + idx, y, mask=keep)
    if pid == 0:
        tl.store(count_ptr, tl.sum(keep.to(tl.int32), axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mask_value):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(input_size))
        self.mask_value = mask_value

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        count = torch.zeros(1, device=x.device, dtype=torch.int32)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _expm1_where_masked_select_kernel[grid](
            x,
            self.dummy_param,
            out,
            count,
            n,
            BLOCK=BLOCK,
        )
        keep_count = int(count.item())
        return out[:keep_count]
