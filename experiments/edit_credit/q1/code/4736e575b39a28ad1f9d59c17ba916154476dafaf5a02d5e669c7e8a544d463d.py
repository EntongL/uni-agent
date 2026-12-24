import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(Pp, Op, M, BLOCK_SIZE: tl.constexpr):
    # Pp is a contiguous float32 tensor (2M,) holding the real/imag halves of
    # the complex input in row-major order: Pp[2*i]=re_i, Pp[2*i+1]=im_i.
    # The correct result of view_as_real(exp(x)) is the elementwise float32
    # exp of each half: out[2*i]=exp(re_i), out[2*i+1]=exp(im_i).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    base = offs * 2
    re_in = tl.load(Pp + base, mask=mask)
    im_in = tl.load(Pp + base + 1, mask=mask)

    tl.store(Op + base, tl.exp(re_in), mask=mask)
    tl.store(Op + base + 1, tl.exp(im_in), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64 tensor of shape (B, H, W).
        B, H, W = x.shape
        M = B * H * W

        # Reinterpret each complex element as its (real, imag) float32 pair in
        # one contiguous float32 tensor, in the same row-major order as
        # torch.view_as_real.  Split via reshape (NPU `view` rejects the
        # (B,H,W,2) split, reshape does not).
        p = x.contiguous().reshape(M, 2).float()
        p = p.reshape(-1)  # (2M,), contiguous

        out = torch.empty((2 * M,), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](p, out, M, BLOCK_SIZE=BLOCK_SIZE)

        # reshape to (B, H, W, 2) to match torch.view_as_real output
        return out.view(B, H, W, 2)
