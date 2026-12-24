import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, N, mask_value, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    idx = offs
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_cnt = tl.zeros((BLOCK,), dtype=tl.float32)
    while idx < N:
        x = tl.load(X + idx, mask=idx < N, other=0.0)
        m = x >= mask_value
        acc_sum += tl.where(m, x, 0.0)
        acc_cnt += tl.where(m, 1.0, 0.0)
        idx += tl.num_programs(0) * BLOCK
    total_sum = tl.sum(acc_sum, axis=0)
    total_cnt = tl.sum(acc_cnt, axis=0)
    mean = tl.where(total_cnt > 0, total_sum / total_cnt, 0.0)
    tl.store(Out, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty((), dtype=torch.float32, device=x.device)
        n = x.numel()
        x_flat = x.reshape(-1)
        BLOCK = 256
        grid = (256,)
        _masked_select_mean_kernel[grid](
            x_flat, out, n, self.mask_value, BLOCK=BLOCK,
        )
        return out
