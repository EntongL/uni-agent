import math

import torch
import triton
import triton.language as tl


# tan(1.0) in float32, exactly matching the reference's torch.tan on the
# 0/1 boolean tensor (golden = float32(tan(1.0)) = 1.5574077367782593).
# Stored in a scalar tensor and loaded inside the kernel so the scale is a
# data-dependent (non-constant) value and the multiply is not folded away.
_TAN_ONE_F32 = float(torch.tensor(math.tan(1.0), dtype=torch.float32).item())


@triton.jit
def _isin_tan_kernel(
    x_ptr,
    v_ptr,
    out_ptr,
    scale_ptr,
    n,
    m,
    x_stride,
    v_stride,
    BLOCK_X: tl.constexpr,
):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n
    x = tl.load(x_ptr + x_offs * x_stride, mask=x_mask, other=0)

    # Data-dependent scale: a memory load cannot be constant-folded, so the
    # multiply below is guaranteed to execute.
    tan_one = tl.load(scale_ptr)

    # Accumulate a 0/1 float "is-in" mask (avoids a boolean intermediate).
    isin_f = tl.zeros([BLOCK_X], dtype=tl.float32)
    for i in range(0, m):
        v = tl.load(v_ptr + i * v_stride)
        isin_f += (x == v).to(tl.float32)
    # Membership is binary regardless of duplicates.
    isin_f = tl.minimum(isin_f, 1.0)

    # result = isin_float * tan(1.0); tan(0)=0, tan(1)=tan_one.
    out = isin_f * tan_one
    tl.store(out_ptr + x_offs * x_stride, out, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens
        self._scale = torch.tensor(_TAN_ONE_F32, dtype=torch.float32)

    def forward(self, input_tensor, vocab_tensor):
        x = input_tensor.contiguous()
        v = vocab_tensor.contiguous()
        n = x.numel()
        m = v.numel()
        out = torch.empty_like(x)
        scale = self._scale.to(device=x.device, dtype=torch.float32).contiguous()
        BLOCK_X = 256
        grid = (triton.cdiv(n, BLOCK_X),)
        _isin_tan_kernel[grid](
            x,
            v,
            out,
            scale,
            n,
            m,
            1,
            1,
            BLOCK_X=BLOCK_X,
        )
        return out.view(input_tensor.shape)
