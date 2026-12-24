import torch
import triton
import triton.language as tl


@triton.jit
def _eq_gt_kernel(X, EQ_OUT, GT_OUT, threshold_eq, threshold_gt,
                  n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    eq_res = (x == threshold_eq)
    gt_res = (x > threshold_gt)
    tl.store(EQ_OUT + block_off, eq_res, mask=block_mask)
    tl.store(GT_OUT + block_off, gt_res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold_eq, threshold_gt):
        super().__init__()
        self.input_size = input_size
        self.threshold_eq = float(threshold_eq)
        self.threshold_gt = float(threshold_gt)

    def forward(self, x, y):
        x = x.contiguous()
        eq_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        gt_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_block = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _eq_gt_kernel[(n_block,)](
            x, eq_out, gt_out,
            self.threshold_eq, self.threshold_gt,
            n_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        return eq_out, gt_out
