import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver


def _num_cores() -> int:
    props = driver.active.utils.get_device_properties(torch.npu.current_device())
    return int(props["num_aicore"])


@triton.jit
def add_rmsnorm_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    rows,
    cols,
    eps,
    BLOCK: tl.constexpr,
    OUT_CODE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for row in range(pid, rows, nprog):
        base = row * cols
        acc = tl.zeros((), dtype=tl.float32)
        for col in range(0, cols, BLOCK):
            offs = col + tl.arange(0, BLOCK)
            mask = offs < cols
            h = tl.load(x_ptr + base + offs, mask=mask, other=0).to(tl.float32)
            residual = tl.load(r_ptr + base + offs, mask=mask, other=0).to(tl.float32)
            val = h + residual
            acc += tl.sum(val * val, axis=0)
        inv_rms = tl.rsqrt(acc / cols + eps)
        for col in range(0, cols, BLOCK):
            offs = col + tl.arange(0, BLOCK)
            mask = offs < cols
            h = tl.load(x_ptr + base + offs, mask=mask, other=0).to(tl.float32)
            residual = tl.load(r_ptr + base + offs, mask=mask, other=0).to(tl.float32)
            weight = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
            out = (h + residual) * inv_rms * weight
            if OUT_CODE == 0:
                stored = out.to(tl.float32)
            elif OUT_CODE == 1:
                stored = out.to(tl.float16)
            else:
                stored = out.to(tl.bfloat16)
            tl.store(y_ptr + base + offs, stored, mask=mask)


def run(hidden_states, residual, weight, eps=1e-6):
    hidden_states = hidden_states.contiguous()
    residual = residual.contiguous()
    weight = weight.contiguous()
    cols = weight.numel()
    rows = hidden_states.numel() // cols
    y = torch.empty_like(hidden_states)
    if hidden_states.numel() == 0:
        return y
    code = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[hidden_states.dtype]
    add_rmsnorm_kernel[(_num_cores(),)](
        hidden_states,
        residual,
        weight,
        y,
        rows,
        cols,
        float(eps),
        BLOCK=256,
        OUT_CODE=code,
    )
    return y
