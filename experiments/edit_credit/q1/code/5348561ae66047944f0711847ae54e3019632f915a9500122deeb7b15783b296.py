import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_reduce_kernel(logits_ptr, targets_ptr, sum_ptr, numel, BLOCK: tl.constexpr):
    # Program 0 resets the accumulator; all programs reduce their chunk.
    if tl.program_id(0) == 0:
        tl.store(sum_ptr, 0.0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    chunk = tl.cdiv(numel, num_progs)
    start = pid * chunk
    end = tl.minimum(start + chunk, numel)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
        z = tl.load(targets_ptr + offs, mask=mask, other=0.0)
        loss = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
        acc += tl.where(mask, loss, 0.0)
    total = tl.sum(acc)
    tl.atomic_add(sum_ptr, total)


@triton.jit
def _finalize_kernel(sum_ptr, out_ptr, numel):
    total = tl.load(sum_ptr)
    mean_loss = total / numel
    tl.store(out_ptr, tl.sqrt(mean_loss))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._buf = None
        self._out = None

    def _ensure_buffers(self, dtype, device):
        if self._buf is None or self._buf.device != device or self._buf.dtype != dtype:
            self._buf = torch.empty(1, dtype=dtype, device=device)
            self._out = torch.empty(1, dtype=dtype, device=device)

    def forward(self, logits, targets):
        numel = logits.numel()
        self._ensure_buffers(logits.dtype, logits.device)
        BLOCK = 1024
        _bce_reduce_kernel[(256,)](logits, targets, self._buf, numel, BLOCK=BLOCK)
        _finalize_kernel[(1,)](self._buf, self._out, numel)
        return self._out
