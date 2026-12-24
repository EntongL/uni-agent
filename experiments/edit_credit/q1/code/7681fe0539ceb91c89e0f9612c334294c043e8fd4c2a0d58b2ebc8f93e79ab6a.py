import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_fwd(x_ptr, out_ptr, N, H, W, C, pad, BLOCK: tl.constexpr):
    # x shape: (N, C, H, W)
    # p = x.permute(0, 2, 3, 1)  ->  p[n, h, w, c] = x[n, c, h, w]
    # out = p ^ roll(p, shifts=1, dims=1)   (roll along the height axis, wraparound)
    #   rolled[n, h, w, c] = p[n, (h - 1) % H, w, c]
    #   out[n, h, w, c]    = x[n, c, h, w] ^ x[n, c, (h - 1) % H, w]
    total = N * H * W * C
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        c = offs % C
        nwh = offs // C
        w = nwh % W
        nw = nwh // W
        h = nw % H
        n = nw // H
        h_prev = (h - 1) % H
        idx_cur = ((n * C + c) * H + h) * W + w
        idx_prev = ((n * C + c) * H + h_prev) * W + w
        a = tl.load(x_ptr + idx_cur, mask=mask, other=0)
        b = tl.load(x_ptr + idx_prev, mask=mask, other=0)
        tl.store(out_ptr + offs, a ^ b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        _permute_bitwise_xor_fwd[(256,)](x, out, N, H, W, C, 0, BLOCK=2048)
        return out
