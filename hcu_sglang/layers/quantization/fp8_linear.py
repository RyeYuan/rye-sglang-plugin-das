# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import torch
from hcu_sglang.layers.glm53_decode import fp8_gemm, try_o_proj_quant
from sglang.srt.layers.quantization import fp8_utils as N
from hcu_sglang.utils.detection import is_hcu
from hcu_sglang.layers.quantization.fp8_fallback import _apply_fallback_scaled_mm
from hcu_sglang.layers.quantization.fp8_scaled_mm import triton_scaled_mm
from sglang.srt.runtime_context import get_disagg

try:
    import deepgemm
except ImportError:
    deepgemm = None

_is_hcu = is_hcu()
_sglang_enable_torch_compile = N.get_bool_env_var("SGLANG_ENABLE_TORCH_COMPILE")
_DG_FP8_ALPHA = torch.tensor(1, dtype=torch.float32, device="cpu")
_DG_FP8_BETA = torch.tensor(0, dtype=torch.float32, device="cpu")
_DG_OP_FP8_GEMM = getattr(getattr(deepgemm, "op", None), "fp8_gemm", None)
_DG_FP8_GEMM_NT = getattr(deepgemm, "fp8_gemm_nt", None)
_IS_GFX946: bool | None = None


def _is_gfx946(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    global _IS_GFX946
    if _IS_GFX946 is None:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        _IS_GFX946 = arch.split(":", 1)[0] == "gfx946"
    return _IS_GFX946


def _resolve_nk_weight(b_q: torch.Tensor, k: int) -> tuple[torch.Tensor, int]:
    if b_q.shape[1] == k and (
        b_q.is_contiguous()
        or not (b_q.shape[0] == k and b_q.t().is_contiguous())
    ):
        b_nk = b_q if b_q.is_contiguous() else b_q.contiguous()
        return b_nk, b_nk.shape[0]
    b_t = b_q.t()
    b_nk = b_t if b_t.is_contiguous() else b_t.contiguous()
    return b_nk, b_nk.shape[0]


def _align16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous() or (t.data_ptr() & 15) != 0:
        return t.contiguous().clone()
    return t


def _deepgemm_gfx946_fp8_nt(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    if (
        _DG_FP8_GEMM_NT is None
        or a_q.dtype != torch.float8_e4m3fn
        or b_q.dtype != torch.float8_e4m3fn
        or a_s.dtype != torch.float32
        or b_s.dtype != torch.float32
        or out.dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    if b_q.dim() == 3:
        if a_q.shape[1] == 0:
            return True
        if a_q.shape[2] % 32 != 0:
            return False
        for i in range(b_q.shape[0]):
            if not _deepgemm_gfx946_fp8_nt(a_q[i], a_s[i], b_q[i], b_s[i], out[i]):
                return False
        return True
    m, k = a_q.shape[0], a_q.shape[1]
    if m == 0:
        return True
    if k % 32 != 0:
        return False
    b_nk, n = _resolve_nk_weight(b_q, k)
    if (
        m >= 1536
        and m % 256 == 0
        and k % 512 == 0
        and n >= 256
        and (n & (n - 1)) == 0
        and ((m // 256) * (n // 256) < 64 or k > 16384)
    ):
        return False
    if a_s.numel() == m:
        sa = a_s.reshape(m)
    elif a_s.numel() == 1:
        sa = a_s.reshape(1).expand(m).contiguous()
    else:
        return False
    if b_s.numel() == n:
        sb = b_s.reshape(n)
    elif b_s.numel() == 1:
        sb = b_s.reshape(1).expand(n).contiguous()
    else:
        return False
    a_in = _align16(a_q)
    b_in = _align16(b_nk)
    sa_in = _align16(sa)
    sb_in = _align16(sb)
    if out.dtype == torch.bfloat16 and out.is_contiguous() and (out.data_ptr() & 15) == 0:
        _DG_FP8_GEMM_NT((a_in, sa_in), (b_in, sb_in), out)
    else:
        d_tmp = torch.empty((m, n), device=out.device, dtype=torch.bfloat16)
        _DG_FP8_GEMM_NT((a_in, sa_in), (b_in, sb_in), d_tmp)
        out.copy_(d_tmp)
    return True


def _scaled_mm_fp8_fallback(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    out: torch.Tensor,
) -> None:
    if b_q.dim() == 3:
        for i in range(b_q.shape[0]):
            _scaled_mm_fp8_fallback(a_q[i], a_s[i], b_q[i], b_s[i], out[i])
        return
    m, k = a_q.shape[0], a_q.shape[1]
    if m == 0:
        return
    b_nk, n = _resolve_nk_weight(b_q, k)
    scale_a = a_s.reshape(m, 1) if a_s.numel() == m else a_s.reshape(1, 1)
    if out.dtype == torch.float32:
        a_f32 = a_q.float() * scale_a
        b_s_col = b_s.reshape(n, 1) if b_s.numel() == n else b_s.reshape(1, 1)
        chunk = 4096
        if n <= chunk:
            b_f32 = b_nk.float()
            b_f32.mul_(b_s_col)
            torch.mm(a_f32, b_f32.t(), out=out)
            return
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            b_f32 = b_nk[start:end].float()
            b_f32.mul_(b_s_col[start:end] if b_s.numel() == n else b_s_col)
            out[:, start:end].copy_(torch.mm(a_f32, b_f32.t()))
        return
    b_mat = b_nk.t()
    scale_b = b_s.reshape(1, n) if b_s.numel() == n else b_s.reshape(1, 1)
    res = torch._scaled_mm(
        a_q, b_mat, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
    )
    out.copy_(res)


def fast_fp8_gemm(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    out: torch.Tensor,
) -> None:
    if a_q.is_cuda and a_q.dtype == torch.float8_e4m3fn and _is_gfx946(a_q.device):
        if _deepgemm_gfx946_fp8_nt(a_q, a_s, b_q, b_s, out):
            return
        _scaled_mm_fp8_fallback(a_q, a_s, b_q, b_s, out)
        return
    if _DG_OP_FP8_GEMM is not None and a_q.dtype == torch.float8_e4m3fn:
        if b_q.dim() == 3:
            batch = b_q.shape[0]
            m, k = a_q.shape[1], a_q.shape[2]
            b1, b2 = b_q.shape[1], b_q.shape[2]
        else:
            batch = 1
            m, k = a_q.shape[0], a_q.shape[1]
            b1, b2 = b_q.shape[0], b_q.shape[1]
        n = b1 if b2 == k else b2
        _DG_OP_FP8_GEMM(
            b_q, a_q, b_s, a_s, out, n, m, k, batch, "TN",
            _DG_FP8_ALPHA, _DG_FP8_BETA, None,
        )
        return
    fp8_gemm(a_q, a_s, b_q, b_s, out)


def apply_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: N.Optional[torch.Tensor] = None,
    input_scale_ub: N.Optional[torch.Tensor] = None,
    bias: N.Optional[torch.Tensor] = None,
    cutlass_fp8_supported: bool = N.cutlass_fp8_supported(),
    use_per_token_if_dynamic: bool = False,
    pad_output: N.Optional[bool] = None,
    compressed_tensor_quant: bool = False,
    pre_quant_output_dtype: N.Optional[torch.dtype] = None,
) -> torch.Tensor:
    # Note: we pad the input because torch._scaled_mm is more performant
    # for matrices with batch dimension > 16.
    # This could change in the future.
    # We also don't pad when using torch.compile,
    # as it breaks with dynamic shapes.
    if pad_output is None:
        pad_output = not cutlass_fp8_supported and not _sglang_enable_torch_compile
    output_padding = 17 if pad_output else None

    if _is_hcu and isinstance(input, tuple):
        # HCU: the caller already produced an (fp8 activation, scale) pair, so
        # skip quantization entirely and run the DeepGEMM FP8 GEMM directly.
        output_shape = [*input[0].shape[:-1], weight.shape[1]]
        qinput = input[0].view(-1, input[0].shape[-1])
        x_scale = input[1]
        if x_scale.dim() > 2:
            x_scale = x_scale.view(-1, x_scale.shape[-1])
        output = torch.empty((qinput.shape[0], weight.shape[1]), device=qinput.device, dtype=pre_quant_output_dtype or torch.bfloat16)
        fast_fp8_gemm(qinput, x_scale, weight, weight_scale, output)
        if bias is not None:
            output += bias

        return output.view(*output_shape)

    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[1]]

    # A pre-quantized fp8 activation (e.g. from a fused RMSNorm+quant kernel)
    # carries no original dtype: skip re-quant, reuse its supplied per-tensor
    # or per-token input scale, and emit ``pre_quant_output_dtype`` (the model's
    # activation dtype, propagated by the producer) or bf16 if omitted.
    input_prequantized = input_2d.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    )
    if input_prequantized:
        output_dtype = pre_quant_output_dtype or torch.bfloat16
    else:
        output_dtype = input.dtype

    channelwise_cutlass = (
        cutlass_fp8_supported and weight_scale.numel() == weight.shape[1]
    )
    cutlass_compatible_b = weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
    use_cutlass_channelwise_gemm = (
        channelwise_cutlass and cutlass_compatible_b and not N.use_triton_w8a8_fp8_kernel
    )
    # Consider a tuned Triton tile only where the shape would otherwise go to
    # CUTLASS (that is the path the offline sweep tuned against). On by default;
    # SGLANG_ENABLE_FP8_GEMM_CONFIG_TUNE=0 is the kill switch.
    use_tuned_triton_channelwise = (
        use_cutlass_channelwise_gemm and N.envs.SGLANG_ENABLE_FP8_GEMM_CONFIG_TUNE.get()
    )
    native_scalar_a_scale = use_cutlass_channelwise_gemm and (
        N.get_platform().is_sm90 or N.get_platform().is_sm100 or N.get_platform().is_sm120
    )

    if input_prequantized:
        assert input_scale is not None and input_scale.numel() in (
            1,
            input_2d.shape[0],
        )
        qinput = input_2d
        if (
            input_scale.numel() == 1
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            # Unsupported CUTLASS epilogues require one A scale per row.
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
        else:
            x_scale = input_scale
    elif (
        _is_hcu
        and N.envs.SGLANG_HCU_GLM53_FP8_DECODE_NATIVE_OPS.get()
        and get_disagg().disaggregation_mode == "decode"
        and input_scale is None
        and input_scale_ub is None
        and use_per_token_if_dynamic
        and input_2d.dtype == torch.bfloat16
        and weight.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.float32
        and weight_scale.numel() == weight.shape[1]
    ):
        from lightop.quant import per_token_quant_fp8

        quant_input = input_2d.contiguous()
        qinput = torch.empty_like(quant_input, dtype=torch.float8_e4m3fn)
        x_scale = torch.empty((quant_input.shape[0], 1), dtype=torch.float32, device=quant_input.device)
        if not try_o_proj_quant(quant_input, qinput, x_scale):
            qinput, x_scale = per_token_quant_fp8(
                quant_input, dtype=torch.float8_e4m3fn, out_q=qinput, out_scale=x_scale
            )
    elif compressed_tensor_quant:
        # Maybe apply padding to output, see comment in __init__
        num_token_padding = output_padding
        if channelwise_cutlass or (N._is_xpu and weight_scale.numel() == weight.shape[1]):
            # On XPU, sgl-kernel-xpu's native quant kernels require output_q
            # to exactly match input's shape; padded output isn't supported.
            num_token_padding = None
        # For static per-tensor activation scales when using inductor compiler,
        # use pure PyTorch ops instead of the opaque sgl_kernel quant kernel.
        # Inductor fuses these with surrounding ops (RMSNorm, residual add),
        # eliminating a separate kernel launch per linear layer.
        # weight_scale shape does not matter here -- it is only used in the
        # GEMM epilogue, not in the activation quant fusion. Only activates when
        # cuda_graph_config[prefill].tc_compiler=inductor; eager PCG and
        # decode both use the faster custom kernel.

        if (
            input_scale is not None
            and input_scale.numel() == 1
            and N.get_exec().graph.cuda_graph_config.prefill.tc_compiler == "inductor"
        ):
            qinput = (
                (input_2d * input_scale.reciprocal())
                .clamp(min=N.fp8_min, max=N.fp8_max)
                .to(N.fp8_dtype)
            )
            x_scale = input_scale
        else:
            qinput, x_scale = N.scaled_fp8_quant(
                input_2d,
                input_scale,
                num_token_padding=num_token_padding,
                use_per_token_if_dynamic=use_per_token_if_dynamic,
            )
        if (
            input_scale is not None
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
    else:
        if input_scale is not None:
            assert input_scale.numel() == 1
            qinput, x_scale = N.static_quant_fp8(
                input_2d,
                input_scale,
                repeat_scale=channelwise_cutlass and not native_scalar_a_scale,
            )
        else:
            # default use per-token quantization if dynamic
            if N._is_cuda:
                qinput, x_scale = N.sglang_per_token_quant_fp8(input_2d)
            else:
                # TODO(kkhuang): temporarily enforce per-tensor activation scaling if weight is per-tensor scaling
                # final solution should be: 1. add support to per-tensor activation scaling.
                # 2. solve the torch.compile error from weight_scale.numel() == 1 and x_scale.numel() > 1 (below line#308)
                if N._is_hip and weight_scale.numel() == 1:
                    qinput, x_scale = N.scaled_fp8_quant(
                        input_2d,
                        input_scale,
                        use_per_token_if_dynamic=use_per_token_if_dynamic,
                    )
                else:
                    qinput, x_scale = N.per_token_group_quant_fp8(
                        input_2d, group_size=input_2d.shape[1]
                    )

    if _is_hcu:
        if x_scale.dim() > 2:
            x_scale = x_scale.view(-1, x_scale.shape[-1])
        output = torch.empty((qinput.shape[0], weight.shape[1]), device=input.device, dtype=output_dtype)
        fast_fp8_gemm(qinput, x_scale, weight, weight_scale, output)
        output = torch.narrow(output, 0, 0, input_2d.shape[0])
        if bias is not None:
            output += bias

        return output.view(*output_shape)

    if channelwise_cutlass:
        # A tuned config exists only for shapes where tuned Triton beat the
        # CUTLASS dispatch on this GPU; otherwise this is None and the backend
        # choice below is unchanged. weight is [K, N] here.
        tuned_config = (
            N.get_w8a8_channelwise_fp8_config(
                N=weight.shape[1], K=weight.shape[0], M=qinput.shape[0]
            )
            if use_tuned_triton_channelwise
            else None
        )
        if not use_cutlass_channelwise_gemm:
            # Massage the input to be 2D
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput, weight, x_scale, weight_scale, output_dtype, bias
            )
        elif tuned_config is not None:
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                output_dtype,
                bias,
                block_size_m=tuned_config["BLOCK_SIZE_M"],
                block_size_n=tuned_config["BLOCK_SIZE_N"],
                block_size_k=tuned_config["BLOCK_SIZE_K"],
                use_heuristic=False,
                num_warps=tuned_config["num_warps"],
                num_stages=tuned_config["num_stages"],
            )
        else:
            output = N.fp8_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                out_dtype=output_dtype,
                bias=bias,
            )
        return output.view(*output_shape)

    # torch.scaled_mm supports per tensor weights + activations only
    # so fallback to naive if per channel or per token
    per_tensor_weights = weight_scale.numel() == 1
    # When the number of token is 1,
    # per-token scale has shape (1, 1), per-tensor scale has shape (1) or ().
    per_tensor_activations = (x_scale.numel() == 1) and x_scale.dim() < 2

    if (
        use_per_token_if_dynamic
        and not per_tensor_weights
        and not per_tensor_activations
        # v1.0.1 renames the aiter gate to _use_aiter_ck (fp8_utils.py:3619-3624).
        # The rowwise_scale_layout_supported conjunct of the upstream condition is
        # trivially true here: this body only runs on HCU (non-HCU defers to the
        # upstream apply_fp8_linear), and it is `not _is_xpu or (...)`.
        and (N.USE_ROWWISE_TORCH_SCALED_MM or N._use_aiter_ck)
    ):
        # into this sector means use dynamic per-token-per-channel quant
        # per-token scale quant for input matrix, every row(one token) have one scale factor
        # per-channel scale quant for weight matrix, every col(one channel) have one scale factor
        # Must agree with the load-time predicate that decides whether the
        # weight was pre-shuffled; an unshuffled weight through the aiter path
        # (or a shuffled one through torch._scaled_mm) silently returns garbage.
        if N.use_aiter_bpreshuffle_gemm(weight.shape[1]):
            # gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype)
            # XQ -> input tensor, shape = (m, k)
            # WQ -> weight tensor, shape = (n, k), with preshuffe get better perf
            # x_scale -> input scale tensor, shape = (m, 1)
            # w_scale -> weight scale tensor, shape = (n ,1)
            # dtype -> output dtype
            gemm = (
                N.smallm_fp8_gemm
                if N.smallm_fp8_gemm_supported(qinput, weight.T, x_scale, output_dtype)
                else N.gemm_a8w8_bpreshuffle
            )
            output = gemm(
                XQ=qinput,
                WQ=weight.T,
                x_scale=x_scale,
                w_scale=weight_scale,
                dtype=output_dtype,
            )
            if bias is not None:
                output += bias
            return N._process_scaled_mm_output(output, input_2d.shape, output_shape)
        else:
            # For now validated on ROCm platform
            # fp8 rowwise scaling in torch._scaled_mm is introduced in
            # https://github.com/pytorch/pytorch/pull/144432 using hipBLASLt
            # and ROCm 6.3, which only exists in torch 2.7 and above.
            # For CUDA platform please validate if the
            # torch._scaled_mm support rowwise scaled GEMM
            # Fused GEMM_DQ Rowwise GEMM
            output = torch._scaled_mm(
                qinput,
                weight,
                out_dtype=output_dtype,
                scale_a=x_scale,
                scale_b=weight_scale.t(),
                bias=bias,
            )
            return N._process_scaled_mm_output(output, input_2d.shape, output_shape)

    if per_tensor_weights and per_tensor_activations:
        # Fused GEMM_DQ; _scaled_mm with torch.compile requires len(weight_scale.shape) == len(x_scale.shape)
        if weight_scale.ndim == 0 and x_scale.ndim == 1:
            weight_scale = weight_scale.unsqueeze(0)
        output = torch._scaled_mm(
            qinput,
            weight,
            out_dtype=output_dtype,
            scale_a=x_scale,
            scale_b=weight_scale,
            bias=bias,
        )
        return N._process_scaled_mm_output(output, input_2d.shape, output_shape)

    # Fallback for channelwise case, where we use unfused DQ
    # due to limitations with scaled_mm

    # Symmetric quantized GEMM by definition computes the following:
    #   C = (s_x * X) (s_w * W) + bias
    # This is equivalent to dequantizing the weights and activations
    # before applying a GEMM.
    #
    # In order to compute quantized operands, a quantized kernel
    # will rewrite the above like so:
    #   C = s_w * s_x * (X * W) + bias
    #
    # For the scaled_mm fallback case, we break this down, since it
    # does not support s_w being a vector.
    return _apply_fallback_scaled_mm(
        qinput,
        weight,
        x_scale,
        weight_scale,
        input_2d.shape,
        output_shape,
        bias,
        output_dtype,
    )


def around_apply_fp8_linear(original, *args, **kwargs):
    if not _is_hcu:
        return original(*args, **kwargs)
    return apply_fp8_linear(*args, **kwargs)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(
        "sglang.srt.layers.quantization.fp8_utils.apply_fp8_linear",
        around_apply_fp8_linear, HookType.AROUND,
    )
