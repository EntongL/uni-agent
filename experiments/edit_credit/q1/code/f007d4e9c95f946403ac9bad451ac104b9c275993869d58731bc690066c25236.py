import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, H, W, DIM, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * DIM
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, DIM, BLOCK):
        offs = base + i + tl.arange(0, BLOCK)
        mask = (i + tl.arange(0, BLOCK)) < DIM
        x = tl.load(X + offs, mask=mask, other=0.0)
        acc += x
    mean = tl.sum(acc) / DIM
    is_neg_inf = (mean == float('-inf'))
    tl.store(Out + pid, is_neg_inf.to(tl.int32))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, D, H, W = x.shape
        out = torch.empty((N, 1, H, W), dtype=torch.int32, device=x.device)
        grid = (H * W,)
        _mean_isneginf_kernel[grid](x, out, H, W, D, BLOCK=128)
        return out
