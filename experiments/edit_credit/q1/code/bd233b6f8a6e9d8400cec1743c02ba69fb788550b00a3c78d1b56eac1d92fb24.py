import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, H, W, DIM, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // W
    w = pid % W
    base = (pid * DIM)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, DIM, BLOCK):
        offs = base + i + tl.arange(0, BLOCK)
        mask = (i + tl.arange(0, BLOCK)) < DIM
        x = tl.load(X + offs, mask=mask, other=0.0)
        acc += x
    mean = tl.sum(acc) / DIM
    tl.store(Out + pid, mean < 0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty(shape[0], shape[2], shape[3], dtype=torch.bool, device=x.device)
        N, D, H, W = shape
        grid = (H * W,)
        _mean_isneginf_kernel[grid](x, out, N, H, W, D, BLOCK=128)
        return out
