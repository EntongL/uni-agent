import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, DIM, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = C * H * W
    c = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    base = (pid * DIM) * tl.arange(0, BLOCK)
    acc = tl.load(X + base, mask=tl.arange(0, BLOCK) < DIM, other=0.0).to(tl.float32)
    m = tl.sum(acc) / DIM
    out_idx = (c * H + h) * W + w
    tl.store(Out + out_idx, m < 0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        n = shape[0]
        dim = shape[1]
        c = shape[2]
        h = shape[3]
        w = shape[4] if x.dim() > 4 else 1
        out = torch.empty((n, c, h, w), dtype=torch.bool, device=x.device)
        grid = (c * h * w,)
        _mean_isneginf_kernel[grid](x, out, dim, c, h, w, BLOCK=dim)
        return out
