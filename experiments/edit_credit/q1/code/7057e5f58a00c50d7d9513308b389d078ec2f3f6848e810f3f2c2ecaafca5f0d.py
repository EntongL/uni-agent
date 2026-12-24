import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _re_kernel(REp, IMP, OP, M, BLOCK_SIZE: tl.constexpr):
    # re_out = exp(re) * cos(im)   -- both inputs contiguous stride-1, output contiguous
    pid = tl.program_id(0)
    i = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < M
    re_in = tl.load(REp + i, mask=mask)
    im_in = tl.load(IMP + i, mask=mask)
    v = tl.exp(re_in) * tl.cos(im_in)
    tl.store(OP + i, v, mask=mask)


@triton.jit
def _im_kernel(REp, IMP, OP, M, BLOCK_SIZE: tl.constexpr):
    # im_out = exp(re) * sin(im)   -- both inputs contiguous stride-1, output contiguous
    pid = tl.program_id(0)
    i = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < M
    re_in = tl.load(REp + i, mask=mask)
    im_in = tl.load(IMP + i, mask=mask)
    v = tl.exp(re_in) * tl.sin(im_in)
    tl.store(OP + i, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W
        x = x.contiguous()

        # complex64 -> float32 view of shape (B, H, W, 2); last dim = [real, imag].
        # Splitting the last dim yields two contiguous (B, H, W) float32 views:
        #   RE[i] = real part of element i
        #   IMP[i] = imag part of element i
        xf = x.view(torch.float32)
        split_res = xf.split(1, dim=-1)
        RE = split_res[0].reshape(M)
        IMP = split_res[1].reshape(M)

        # output float32 (B, H, W, 2); last dim = [re_out, im_out].
        out = torch.empty((B, H, W, 2), dtype=torch.float32, device=x.device)
        unbind_res = out.unbind(dim=-1)   # each a contiguous (B, H, W) view
        ORE = unbind_res[0].reshape(M)
        OIM = unbind_res[1].reshape(M)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _re_kernel[grid](RE, IMP, ORE, M, BLOCK_SIZE=BLOCK_SIZE)
        _im_kernel[grid](RE, IMP, OIM, M, BLOCK_SIZE=BLOCK_SIZE)

        return out
