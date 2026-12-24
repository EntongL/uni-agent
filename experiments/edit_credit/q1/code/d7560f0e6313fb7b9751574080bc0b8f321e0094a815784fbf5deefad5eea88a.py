import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr, vec_len, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * vec_len
    y_base = y_ptr + row * vec_len
    dot = tl.zeros((), dtype=tl.float32)
    x_norm = tl.zeros((), dtype=tl.float32)
    y_norm = tl.zeros((), dtype=tl.float32)
    for off in range(0, vec_len, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < vec_len
        x = tl.load(x_base + idx, mask=mask, other=0.0)
        y = tl.load(y_base + idx, mask=mask, other=0.0)
        x = tl.floor(x)
        dot += tl.sum(x * y)
        x_norm += tl.sum(x * x)
        y_norm += tl.sum(y * y)
    denom = tl.sqrt(x_norm) * tl.sqrt(y_norm)
    result = dot / tl.maximum(denom, eps)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        vec_len = x.shape[1]
        _cosine_similarity_kernel[(x.shape[0],)](
            x, y, out, vec_len, 1e-8, BLOCK=128,
        )
        return out
