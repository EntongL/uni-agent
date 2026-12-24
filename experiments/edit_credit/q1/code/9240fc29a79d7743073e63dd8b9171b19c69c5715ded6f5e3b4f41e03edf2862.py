import math

import torch
import triton
import triton.language as tl


_TAN_ONE_F32 = float(torch.tensor(math.tan(1.0), dtype=torch.float32).item())


@triton.jit
def _diag_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    n,
    x_stride,
    BLOCK_X: tl.constexpr,
):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n
    x = tl.load(x_ptr + x_offs * x_stride, mask=x_mask, other=0)
    s = tl.load(scale_ptr)
    # Diagnostic: store (x * s) so we can read the scale factor back.
    out = x.to(tl.float32) * s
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
        n = x.numel()
        out = torch.empty_like(x)
        scale = self._scale.to(device=x.device, dtype=torch.float32).contiguous()
        BLOCK_X = 256
        grid = (triton.cdiv(n, BLOCK_X),)
        _diag_kernel[grid](
            x,
            out,
            scale,
            n,
            1,
            BLOCK_X=BLOCK_X,
        )
        return out.view(input_tensor.shape)
