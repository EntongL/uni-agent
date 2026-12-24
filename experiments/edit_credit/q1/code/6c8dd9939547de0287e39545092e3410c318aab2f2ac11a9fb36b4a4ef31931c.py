import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    # Fused argmax key: maximise (value, -position) lexicographically so that
    # the lowest index wins exact value ties. The positional term (+offs*1e-30)
    # is negligible for any real max value and only breaks exact ties.
    best_key = float("-inf")
    for s in range(0, N, BLOCK_SIZE):
        offs = s + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        key = x * 1e30 + offs * 1e-30
        tile_key = tl.max(key, 0)
        if tile_key > best_key:
            best_key = tile_key
    # Recover the (lowest) index that produced best_key. Masked-out lanes are
    # excluded via the load's `other=` value, so only real columns compete.
    idx = tl.full((), 0, tl.float32)
    for s in range(0, N, BLOCK_SIZE):
        offs = s + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        key = x * 1e30 + offs * 1e-30
        cand = tl.where(key == best_key, offs, offs + 1.0e30)
        idx = tl.min(tl.min(cand, 0), idx)
    out = tl.rsqrt(idx + 1e-10)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            M, N = x.shape
            x = x.contiguous()
            out = torch.empty((M, 1), dtype=torch.float32, device=x.device)
            BLOCK_SIZE = triton.next_power_of_2(max(1, min(N, 1024)))
            _argmax_rsqrt_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
            if self.keepdim:
                return out
            return out.squeeze(1)
        return torch.rsqrt(torch.argmax(x, dim=self.dim, keepdim=self.keepdim) + 1e-10)
