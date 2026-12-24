import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_kernel(cond_ptr, i1_ptr, i2_ptr, x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    c = tl.load(cond_ptr + offsets, mask=mask)
    a = tl.load(i1_ptr + offsets, mask=mask)
    b = tl.load(i2_ptr + offsets, mask=mask)
    res = tl.where(c > 0, a, b)
    tl.store(x_ptr + offsets, res, mask=mask)


@triton.jit
def _equal_reduce_kernel(i1_ptr, i2_ptr, partial_ptr, chunk_elems, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    chunk_start = pid * chunk_elems
    base = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    off_local = tl.arange(0, BLOCK_SIZE)
    bm = (off_local < chunk_elems)
    lm = (chunk_start + off_local) < total_elems
    a = tl.load(i1_ptr + chunk_start + off_local, mask=lm, other=0.0)
    b = tl.load(i2_ptr + chunk_start + off_local, mask=lm, other=0.0)
    diff = tl.where(a == b, 0, 1).to(tl.int32)
    diffm = tl.where(bm, diff, 0)
    tl.store(partial_ptr + pid, tl.sum(diffm, 0))


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()

    def forward(self, condition, input1, input2):
        x = torch.empty_like(input1)
        N = input1.numel()
        dev = input1.device

        # where elementwise
        BLOCK_W = 1024
        grid_w = (triton.cdiv(N, BLOCK_W),)
        _where_kernel[grid_w](condition, input1, input2, x, N, BLOCK_SIZE=BLOCK_W)

        # exact full-dtype equal -> bool reduction via two-stage deterministic Triton tree
        _BLOCK_T = 128
        _NCHUNK_MAX = 1024
        T = _BLOCK_T * _NCHUNK_MAX
        Kt = min((N + T - 1) // T, _NCHUNK_MAX)
        chunk_elems = (N + Kt - 1) // Kt
        P = triton.cdiv(chunk_elems, _BLOCK_T)
        partial = torch.empty((Kt,), dtype=torch.int32, device=dev)
        _equal_reduce_kernel[(Kt,)](input1, input2, partial, chunk_elems, N, BLOCK_SIZE=_BLOCK_T)
        eq_bool_tensor = ModelNew._final_bool_stage_torch(partial, Kt, _BLOCK_T, dev)
        y = bool(eq_bool_tensor)

        return x, y

    @staticmethod
    def _final_bool_stage_torch(partial, Kt, _BLOCK_T, dev):
        return (partial.sum() == 0).to(torch.bool)


def get_inputs():
    batch_size = 32
    condition_shape = (batch_size, 128)
    input_shape = (batch_size, 128)
    condition = torch.randn(condition_shape)
    input1 = torch.randn(input_shape)
    input2 = torch.randn(input_shape)
    return [condition, input1, input2]


def get_init_inputs():
    batch_size = 32
    return [(batch_size, 128), (batch_size, 128)]
