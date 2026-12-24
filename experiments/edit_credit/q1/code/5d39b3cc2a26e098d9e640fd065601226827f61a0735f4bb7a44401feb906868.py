import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(x_ptr, out_ptr, mask_value, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sel = x >= mask_value
    total = tl.sum(tl.where(sel, x, 0.0))
    cnt = tl.sum(tl.where(sel, 1.0, 0.0))
    tl.atomic_add(out_ptr, total)
    tl.atomic_add(out_ptr + 1, cnt)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        acc = torch.zeros(2, dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _masked_select_mean_kernel[grid](
            x, acc, self.mask_value, numel, BLOCK=BLOCK,
        )
        total = acc[0]
        cnt = acc[1]
        mean = torch.where(cnt > 0, total / cnt, torch.zeros((), dtype=torch.float32, device=x.device))
        return mean
