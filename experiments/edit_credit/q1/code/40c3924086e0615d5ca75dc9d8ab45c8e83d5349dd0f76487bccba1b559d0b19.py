import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, MaskValue, N, BLOCK: tl.constexpr):
    base = tl.program_id(0) * BLOCK
    idx = base
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_cnt = tl.zeros((BLOCK,), dtype=tl.float32)
    while idx < N:
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        m = x >= MaskValue
        acc_sum += tl.where(m, x.to(tl.float32), 0.0)
        acc_cnt += m.to(tl.float32)
        idx += BLOCK
    result = tl.sum(acc_sum) / tl.sum(acc_cnt)
    tl.store(Out, result)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty((), dtype=torch.float32, device=x.device)
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        BLOCK = 256
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x_flat, out, self.mask_value, n, BLOCK=BLOCK
        )
        return out
