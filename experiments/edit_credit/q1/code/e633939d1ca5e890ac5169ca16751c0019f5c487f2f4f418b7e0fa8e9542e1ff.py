import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, MaskValue, N, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_cnt = tl.zeros((), dtype=tl.float32)
    while idx < N:
        x = tl.load(X + idx)
        m = x >= MaskValue
        acc_sum += tl.sum(tl.where(m, x, 0.0).to(tl.float32))
        acc_cnt += tl.sum(m.to(tl.float32))
        idx += BLOCK
    result = acc_sum / acc_cnt
    tl.store(Out, result)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty((), dtype=torch.float32, device=x.device)
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x_flat, out, self.mask_value, n, BLOCK=256
        )
        return out
