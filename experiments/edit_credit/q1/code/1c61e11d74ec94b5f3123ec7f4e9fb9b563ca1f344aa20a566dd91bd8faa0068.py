import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(x_ptr, out_ptr, mask_value, numel, BLOCK: tl.constexpr):
    total = 0.0
    cnt = 0.0
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, numel, num_prog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        sel = x >= mask_value
        total += tl.sum(tl.where(sel, x, 0.0))
        cnt += tl.sum(tl.where(sel, 1.0, 0.0))
    mean = tl.where(cnt > 0, total / cnt, 0.0)
    tl.store(out_ptr, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(1, dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x, out, self.mask_value, numel, BLOCK=BLOCK,
        )
        return out[0]
