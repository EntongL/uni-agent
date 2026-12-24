import torch
import triton
import triton.language as tl


@triton.jit
def _eq_gt_kernel(x_ptr, eq_out_ptr, gt_out_ptr,
                   threshold_eq, threshold_gt,
                   n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(x_ptr + block_offset, mask=block_mask)
    eq = (x == threshold_eq)
    gt = (x > threshold_gt)
    tl.store(eq_out_ptr + block_offset, eq, mask=block_mask)
    tl.store(gt_out_ptr + block_offset, gt, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold_eq, threshold_gt):
        super().__init__()
        self.input_size = input_size
        self.threshold_eq = threshold_eq
        self.threshold_gt = threshold_gt

    def forward(self, x, y):
        eq_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        gt_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_gt_kernel[grid](x, eq_out, gt_out,
                            self.threshold_eq, self.threshold_gt,
                            n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return eq_out, gt_out
