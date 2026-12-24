import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_absdiff_kernel(x_ptr, target_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    diff = tl.abs(x + t)
    tl.store(out_ptr + offs, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x2d = x.reshape(-1)
        t2d = target.reshape(-1)
        N = x2d.numel()
        dev = x.device
        out = torch.empty_like(x2d)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_l1_absdiff_kernel[grid](x2d, t2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        total = out.sum()
        loss = total / N
        if not (loss.dim() == 0):
            loss = loss.reshape(())
        return loss


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = torch.nn.functional.l1_loss(-x, target)
    m = ModelNew(128, 128)
    got = m(x, target)
    print("ref", ref.item(), "got", got.item(), "diff", abs(ref.item() - got.item()))
