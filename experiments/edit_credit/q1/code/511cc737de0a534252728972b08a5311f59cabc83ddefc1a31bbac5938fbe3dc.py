import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x shape: (N, C, H, W) with C=3
    # p = permute(x, (0,2,3,1))  -> p[n, h, w, c] = x[n, c, h, w]
    # out = p ^ roll(p, shifts=1, dims=1)  (roll along h with wraparound)
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h+1)%H, w]
    pid = tl.program_id(0)
    total = N * H * W * 3
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        c = offs % 3
        nwh = offs // 3
        w = nwh % W
        nw = nwh // W
        h = nw % H
        n = nw // H
        h_next = (h + 1) % H
        idx_c = ((n * 3 + c) * H + h) * W + w
        idx_cn = ((n * 3 + c) * H + h_next) * W + w
        a = tl.load(x_ptr + idx_c, mask=mask, other=0)
        b = tl.load(x_ptr + idx_cn, mask=mask, other=0)
        tl.store(out_ptr + offs, a ^ b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, N, H, W, BLOCK=1024)
        return out
