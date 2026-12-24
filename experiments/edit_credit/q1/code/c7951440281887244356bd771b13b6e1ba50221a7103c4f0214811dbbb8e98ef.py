import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, MaskValue, Sum, Count, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    for base in range(offs, N, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + idx, mask=mask, other=0.0)
        sel = vals >= MaskValue
        tl.store(Sum, tl.sum(tl.where(sel, vals, 0.0)), mask=tl.zeros([1], tl.int1))
        tl.store(Count, tl.sum(tl.where(sel, 1.0, 0.0)), mask=tl.zeros([1], tl.int1))


@triton.jit
def _masked_select_mean_kernel_atomic(X, MaskValue, Sum, Count, N, BLOCK: tl.constexpr):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + idx, mask=mask, other=0.0)
        sel = vals >= MaskValue
        tl.atomic_add(Sum, tl.sum(tl.where(sel, vals, 0.0)))
        tl.atomic_add(Count, tl.sum(tl.where(sel, 1.0, 0.0)))


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        out = torch.empty(1, dtype=x.dtype, device=dev)
        sum_buf = torch.zeros(1, dtype=x.dtype, device=dev)
        cnt_buf = torch.zeros(1, dtype=x.dtype, device=dev)
        BLOCK = 1024
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x, self.mask_value, sum_buf, cnt_buf, n, BLOCK=BLOCK,
        )
        tl_mean = sum_buf / cnt_buf
        torch.copy_(out, tl_mean)
        return out.reshape(())
