import torch
import triton
import triton.language as tl


@triton.jit
def _eq_gt_kernel(
    x_ptr,
    out_eq_ptr,
    out_gt_ptr,
    threshold_eq,
    threshold_gt,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offs < n_elements
    x = tl.load(x_ptr + block_offs, mask=block_mask)
    eq_res = (x == threshold_eq)
    gt_res = (x > threshold_gt)
    tl.store(out_eq_ptr + block_offs, eq_res, mask=block_mask)
    tl.store(out_gt_ptr + block_offs, gt_res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold_eq, threshold_gt):
        super().__init__()
        self.input_size = input_size
        self.threshold_eq = threshold_eq
        self.threshold_gt = threshold_gt

    def forward(self, x, y):
        x = x.contiguous()
        n_elements = x.numel()
        out_eq = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out_gt = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_gt_kernel[grid](
            x,
            out_eq,
            out_gt,
            self.threshold_eq,
            self.threshold_gt,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_eq, out_gt
