import torch
import triton
import triton.language as tl


@triton.jit
def _fused_c1_sum_kernel(X, OUT, B, C, H, W, CS, CB, CC, CW, CSO, CBO, CCO, CWO,
                         BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_bl = tl.program_id(1)
    bl = tl.program_id(2)
    l = bl % W
    bhl = bl // W
    h = bhl % H
    b = bhl // H
    c0 = pid_c * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_i = offs_c * CS
    offs_j = h * CS
    offs_k = l * CS
    offs_b = b * CS
    offs_s = offs_i + offs_j + offs_k + offs_b
    val = tl.load(X + offs_s, mask=mask_c, other=0.0)
    val = val + offs_i.to(val.dtype) + h + l
    run = tl.cumsum(val, 0)
    ooff_i = offs_c * CBO
    ooff_j = h * CBO
    ooff_k = l * CBO
    ooff_b = b * CBO
    ooffs = ooff_i + ooff_j + ooff_k + ooff_b
    tl.store(OUT + ooffs, run, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        assert self.dim == 1, "this kernel is specialized for cumsum over dim 1 (channels)"
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            acc = x
        else:
            acc = x.float()
        grid = (triton.cdiv(C, 4), triton.cdiv(H * W, 32), B)
        _fused_c1_sum_kernel[grid](
            acc, out, B, C, H, W,
            C * H * W, H * W, W, 1,
            H * W, W, 1, 1,
            BLOCK_C=4,
        )
        return out
