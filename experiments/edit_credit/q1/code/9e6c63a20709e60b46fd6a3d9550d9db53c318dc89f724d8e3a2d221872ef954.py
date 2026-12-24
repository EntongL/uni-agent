import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Out,
                         M, K,
                         Mean,
                         BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each program handles a chunk of the M rows.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_m = pid * BLOCK
    mask_m = offs_m < M
    base = X + offs_m * K
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, K, BLOCK):
        offs_k = i + tl.arange(0, BLOCK)
        ptrs = base + offs_k[None, :]
        mask = mask_m[:, None] & (offs_k[None, :] < K)
        vals = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(vals, axis=1)
    mean = s / K.to(tl.float32)
    # tl.store implicitly casts the fp32 value to the output pointer element type.
    tl.store(Out + offs_m, mean + Mean, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 4:
            N, C, H, W = x.shape
        else:
            # Fallback for an already 2-D flattened input.
            N, C = x.shape
            H = W = 1
        K = C * H * W
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        mval = float(self.mean.item())
        _flatten_mean_kernel[grid](x, out, N, K, mval, BLOCK=BLOCK)
        return out
