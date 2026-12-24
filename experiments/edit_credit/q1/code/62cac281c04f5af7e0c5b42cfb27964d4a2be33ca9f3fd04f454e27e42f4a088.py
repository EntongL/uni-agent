import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, t_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask)
    tv = tl.load(t_ptr + offs, mask=mask)
    # neg(x) - target = -x - t ; l1 = |neg(x) - t|
    diff = -xv - tv
    part = tl.sum(tl.abs(diff), 0)
    tl.store(out_ptr + pid, part)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        orig_shape = x.shape
        xf = x.reshape(-1)
        tf = target.reshape(-1)
        n_elem = xf.numel()

        BLOCK_SIZE = 1024
        num_blocks = (n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE
        partial = torch.empty(num_blocks, device=x.device, dtype=x.dtype)
        _neg_l1_kernel[(num_blocks,)](xf, tf, partial, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        total = partial.sum()
        loss = total / n_elem
        return loss


if __name__ == "__main__":
    import torch.nn.functional as F
    m_ref = nn.Identity
    x = torch.randn(64, 128)
    t = torch.randn(64, 128)
    ref = F.l1_loss(torch.neg(x), t)
    mine = ModelNew(128, 128)(x, t)
    print("ref", ref.item(), "mine", mine.item(), "diff", (ref - mine).abs().item())
