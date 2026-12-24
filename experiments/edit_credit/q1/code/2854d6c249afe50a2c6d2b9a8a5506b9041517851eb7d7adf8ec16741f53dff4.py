import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_elem_sq_mask_kernel(
    pred_ptr, target_ptr, sq_ptr, mask_ptr,
    total_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offs < total_elements
    p = tl.load(pred_ptr + offs, mask=mask_off)
    t = tl.load(target_ptr + offs, mask=mask_off)
    diff = p - t
    sq = diff * diff
    ne = (p != t)
    tl.store(sq_ptr + offs, sq, mask=mask_off)
    tl.store(mask_ptr + offs, ne, mask=mask_off)


@triton.jit
def _reduce_sum_kernel(
    sq_ptr, out_ptr, total_elements,
    INNER_BLOCK: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * (INNER_BLOCK * NUM_STAGES)
    acc = tl.zeros((INNER_BLOCK,), dtype=sq_ptr.dtype.element_ty)
    for s in tl.range(0, NUM_STAGES):
        offs = base + s * INNER_BLOCK + tl.arange(0, INNER_BLOCK)
        m = offs < total_elements
        v = tl.load(sq_ptr + offs, mask=m, other=0.0)
        acc += v
    r = tl.sum(acc, 0)
    tl.atomic_add(out_ptr, r)


@triton.jit
def _reduce_full_kernel(
    sq_ptr, out_ptr, total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Single-program reduction over total_elements (safe when grid==1)
    acc = tl.zeros((BLOCK_SIZE,), dtype=sq_ptr.dtype.element_ty)
    base = tl.arange(0, BLOCK_SIZE)
    num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for b in tl.range(0, num_blocks):
        offs = b * BLOCK_SIZE + base
        m = offs < total_elements
        v = tl.load(sq_ptr + offs, mask=m, other=0.0)
        acc += v
    r = tl.sum(acc, 0)
    tl.store(out_ptr, r)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        shape = pred_c.shape
        total_elements = pred_c.numel()

        sq = torch.empty(shape, dtype=pred_c.dtype, device=pred_c.device)
        mask = torch.empty(shape, dtype=torch.bool, device=pred_c.device)

        BLOCK_SIZE = 1024
        nprog = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        # clamp launch grid to a sane upper bound; kernel still covers all via nprog only when 1:1
        # Here we keep exact 1:1 mapping so nprog programs each own a fixed tile.
        _mse_elem_sq_mask_kernel[(nprog,)](
            pred_c, target_c, sq, mask, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        reduction = self.reduction
        if reduction == "none":
            loss = sq
        else:
            # compute scalar reduction in Triton
            if reduction == "mean":
                div = float(total_elements)
            else:  # sum
                div = 1.0

            if total_elements <= (16384):
                # single program full reduction
                accbuf = torch.zeros((1,), dtype=pred_c.dtype, device=pred_c.device)
                RB = 4096
                _reduce_full_kernel[(1,)](sq, accbuf, total_elements, BLOCK_SIZE=RB)
            else:
                # multi-program partial then finalize: use atomic into scalar
                accbuf = torch.zeros((1,), dtype=pred_c.dtype, device=pred_c.device)
                INNER_BLOCK = 1024
                NUM_STAGES = 64
                per_prog = INNER_BLOCK * NUM_STAGES
                nred = (total_elements + per_prog - 1) // per_prog
                if nred > 65535:
                    # split into chunks of programs, sequential atomic accumulation
                    CHUNK = 65535
                    done = 0
                    while done < nred:
                        cur = min(CHUNK, nred - done)
                        _reduce_sum_kernel[(cur,)](
                            sq, accbuf, total_elements,
                            INNER_BLOCK=INNER_BLOCK, NUM_STAGES=NUM_STAGES,
                        )
                        done += cur
                else:
                    _reduce_sum_kernel[(nred,)](
                        sq, accbuf, total_elements,
                        INNER_BLOCK=INNER_BLOCK, NUM_STAGES=NUM_STAGES,
                    )

            val = accbuf[0].to(pred_c.dtype) / torch.tensor(div, dtype=pred_c.dtype, device=pred_c.device)
            loss = val

        return loss, mask


def get_inputs():
    batch_size = 128
    pred_shape = (batch_size, 3, 32, 32)
    target_shape = (batch_size, 3, 32, 32)
    return [torch.randn(*pred_shape), torch.randn(*target_shape)]


def get_init_inputs():
    return ["none"]
