import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = C * H * W
    # flattened index over output (batch, h, w, c)
    # each program handles a chunk of the flattened (h,w,c) space for a given batch
    # We loop over batches and over the spatial*channel dimension.
    # Simpler: treat whole tensor flattened; map output flat index -> input.
    # output[b, h, w, c] = input[b, c, h, w] ^ input[b, c, (h+1)%H, w]
    # flat output index i: b = i // (H*W*C); rem = i % (H*W*C)
    # c = rem % C; hw = rem // C; w = hw % W; h = hw // W
    hw_total = H * W
    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (hw_total * C)
        rem = idx % (hw_total * C)
        c = rem % C
        hw = rem // C
        w = hw % W
        h = hw // W
        h_next = (h + 1) % H
        # input flat index: [b, c, h, w]
        in_base = b * (C * hw_total) + c * hw_total
        a = tl.load(X + in_base + h * W + w, mask=mask, other=0)
        bval = tl.load(X + in_base + h_next * W + w, mask=mask, other=0)
        tl.store(Out + idx, a ^ bval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x.permute(0, 2, 3, 1))
        B, C, H, W = x.shape
        total = C * H * W
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, C, H, W, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
