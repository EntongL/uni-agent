import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(
    x_ptr,
    vals_ptr,
    out_ptr,
    N,
    K,
    BLOCK_SIZE: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # ReLU6: clamp(x, 0, 6)
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 6.0)
    # isin: any exact match against the set of K elements
    hit = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for k0 in tl.static_range(0, K, K_BLOCK):
        koff = k0 + tl.arange(0, K_BLOCK)
        kmask = koff < K
        vals = tl.load(vals_ptr + koff, mask=kmask, other=float("inf"))
        m = tl.broadcast_to((x[:, None] == vals[None, :]).to(tl.int1), (BLOCK_SIZE, K_BLOCK))
        hit = tl.maximum(hit, tl.max(m, 1))
    tl.store(out_ptr + offs, hit, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(
            torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        vals = self.isin_elements.contiguous()
        K = vals.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_isin_kernel[grid](x, vals, out, N, K, BLOCK_SIZE=BLOCK_SIZE, K_BLOCK=K)
        return out
