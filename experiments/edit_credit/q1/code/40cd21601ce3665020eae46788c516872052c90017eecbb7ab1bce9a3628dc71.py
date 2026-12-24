import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, MaskValue, Sum, Count, N, BLOCK: tl.constexpr):
    s = tl.zeros([1], dtype=X.dtype.element_ty)
    c = tl.zeros([1], dtype=X.dtype.element_ty)
    for base in range(0, N, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + idx, mask=mask, other=0.0)
        sel = vals >= MaskValue
        s += tl.sum(tl.where(sel, vals, 0.0))
        c += tl.sum(tl.where(sel, 1.0, 0.0))
    tl.store(Sum, tl.sum(s))
    tl.store(Count, tl.sum(c))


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
        _masked_select_mean_kernel[(1,)](
            x, self.mask_value, sum_buf, cnt_buf, n, BLOCK=BLOCK,
        )
        torch.div(sum_buf, cnt_buf, out=out)
        return out.reshape(())
