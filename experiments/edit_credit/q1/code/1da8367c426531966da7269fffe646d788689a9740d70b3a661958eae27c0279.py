import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, B, C, H, W, BLOCK: tl.constexpr):
    n = tl.num_programs(0)
    total = B * H * W * C
    for base in range(0, total, BLOCK * n):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # output / permuted layout (B, H, W, C)
        c = idx % C
        hw = idx // C
        w = hw % W
        h = hw // W
        b = h // H
        # input layout (B, C, H, W)
        in_idx = (b * C + c) * H * W + h * W + w
        cur = tl.load(X + in_idx, mask=mask, other=0)
        # previous element along the permuted H axis (dims=1 of output)
        h_prev = tl.where(h == 0, H - 1, h - 1)
        prev_in = (b * C + c) * H * W + h_prev * W + w
        prev = tl.load(X + prev_in, mask=mask, other=0)
        tl.store(Out + idx, cur ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=torch.uint8, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, BLOCK=1024)
        return torch.as_tensor(out, dtype=torch.uint8)
