import torch
import triton
import triton.language as tl


@triton.jit
def _eq_gt_kernel(X, EqOut, GtOut,
                   threshold_eq, threshold_gt,
                   n_elements,
                   BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    eq = (x == threshold_eq)
    gt = (x > threshold_gt)
    tl.store(EqOut + block_off, eq, mask=mask)
    tl.store(GtOut + block_off, gt, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold_eq, threshold_gt):
        super().__init__()
        self.input_size = input_size
        self.threshold_eq = float(threshold_eq)
        self.threshold_gt = float(threshold_gt)

    def forward(self, x, y):
        x = x.contiguous()
        n_elements = x.numel()
        eq_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        gt_out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _eq_gt_kernel[(n_blocks,)](
            x, eq_out, gt_out,
            self.threshold_eq, self.threshold_gt,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return eq_out, gt_out
