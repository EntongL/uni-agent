import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _frobenius_norm_kernel(x_ptr, out_ptr, partial_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    """Single fused kernel: each program sums a strided slice of x^2,
    the whole grid synchronizes via a device barrier, program 0 reduces the
    partials into 1/fro_norm, and every program scales its slice in place."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Phase 1: per-program partial sum of squares.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))

    # Phase 2: grid-wide barrier so all partials are visible.
    tl.debug_barrier()
    tl.atomic_add(partial_ptr + nprog, 0.0, sem='acq_rel')
    tl.debug_barrier()

    # Phase 3: program 0 reduces the partials into the reciprocal norm.
    if pid == 0:
        total = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, nprog, BLOCK_SIZE):
            idx = off + tl.arange(0, BLOCK_SIZE)
            m = idx < nprog
            v = tl.load(partial_ptr + idx, mask=m, other=0.0)
            total += v
        inv = 1.0 / tl.sqrt(tl.sum(total, axis=0))
        tl.store(partial_ptr + (nprog + 1), inv)
        tl.atomic_add(partial_ptr + nprog, 1.0, sem='acq_rel')
    else:
        done = tl.zeros([1], dtype=tl.int32)
        while tl.load(partial_ptr + nprog, volatile=True) < 1.0:
            pass

    # Phase 4: every program scales its slice.
    scalar = tl.load(partial_ptr + (nprog + 1))
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, x * scalar, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        n = src.numel()
        output = torch.empty_like(src)

        grid = (256,)
        partial = torch.zeros(258, dtype=torch.float32, device=src.device)

        _frobenius_norm_kernel[grid](src, output, partial, n, BLOCK_SIZE=4096)
        return output
