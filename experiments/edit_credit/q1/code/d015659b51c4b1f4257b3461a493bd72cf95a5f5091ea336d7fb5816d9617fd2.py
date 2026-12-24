import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(x_ptr, out_sum_ptr, out_cnt_ptr, n_elements, mask_value, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    idx = offs
    total_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    total_cnt = tl.zeros((BLOCK,), dtype=tl.int32)
    while idx < n_elements:
        offs_idx = idx + tl.arange(0, BLOCK)
        mask = offs_idx < n_elements
        x = tl.load(x_ptr + offs_idx, mask=mask, other=0.0)
        m = x >= mask_value
        vals = tl.where(m, x, 0.0)
        total_sum += vals
        total_cnt += m.to(tl.int32)
        idx += BLOCK
    tl.store(out_sum_ptr, tl.sum(total_sum))
    tl.store(out_cnt_ptr, tl.sum(total_cnt))


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out_sum = torch.empty(1, dtype=torch.float32, device=x.device)
        out_cnt = torch.empty(1, dtype=torch.int32, device=x.device)
        BLOCK = 256
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x, out_sum, out_cnt, n_elements, self.mask_value, BLOCK=BLOCK
        )
        cnt = out_cnt.to(torch.float32)
        mean_value = out_sum / cnt
        return mean_value
