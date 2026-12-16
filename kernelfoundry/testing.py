"""Testing utilities for kernel output validation and static SPIR-V auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntFlag
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
from typing import TYPE_CHECKING, Callable
import numpy as np

if TYPE_CHECKING:
    import torch


def _name_is_tensor(obj):
    """Check if the object is a tensor.

    This function just checks the type name.
    """
    return "tensor" in str(type(obj)).lower()


def _convert_to_numpy(obj):
    """Convert an object to a NumPy array if applicable.
    Args:
        obj: The object to convert.
    Returns:
        A NumPy array if the object can be converted or is already a NumPy array, otherwise
        returns None.
    """
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        return obj.detach().cpu().numpy()
    elif hasattr(obj, "numpy"):
        return obj.numpy()
    elif isinstance(obj, np.ndarray):
        return obj
    else:
        return None


def all_close_with_slack(
    output_reference: "torch.Tensor",
    output_kernel: "torch.Tensor",
    epsilon: float = 1e-7,
    max_rel_err: float = 0.01,
    ratio_below_max_err: float = 0.99,
) -> bool:
    """Check the accuracy of the kernel output compared to the reference output.

    This function computes the absolute relative error between the new and original outputs,
    and determines if the proportion of elements within a specified maximum relative error
    is above a given ratio. Shape mismatches, NaNs, and mismatched infinities are always
    rejected (they are never absorbed by the ``ratio_below_max_err`` slack), while identical
    signed infinities (e.g. causal attention ``-inf`` masks) count as exact matches.

    Args:
        output_reference (torch.Tensor): The reference output tensor.
        output_kernel (torch.Tensor): The kernel output tensor to compare.
        epsilon (float, optional): A small constant to avoid division by zero. Default is 1e-7.
        max_rel_err (float, optional): The maximum relative error allowed. Default is 0.01.
        ratio_below_max_err (float, optional): The minimum required ratio of elements
            with error below the maximum relative error. Default is 0.99.

    Returns:
        bool: True if shapes match, no unexpected non-finite values exist, and the ratio of
            elements with a relative error below ``max_rel_err`` is greater than
            ``ratio_below_max_err``; False otherwise.
    """
    import torch

    if output_kernel.shape != output_reference.shape:
        return False
    if output_reference.numel() == 0:
        return True

    if torch.isnan(output_kernel).any() or torch.isnan(output_reference).any():
        return False

    inf_mask = torch.isinf(output_kernel) | torch.isinf(output_reference)
    if inf_mask.any():
        if not torch.equal(output_kernel[inf_mask], output_reference[inf_mask]):
            return False

    ref_f = (
        output_reference.to(torch.float32)
        if output_reference.dtype.is_floating_point and output_reference.element_size() < 4
        else output_reference
    )
    ker_f = (
        output_kernel.to(torch.float32)
        if output_kernel.dtype.is_floating_point and output_kernel.element_size() < 4
        else output_kernel
    )

    finite_mask = ~inf_mask
    if not finite_mask.any():
        return True

    diff = torch.zeros_like(ref_f, dtype=torch.promote_types(ref_f.dtype, ker_f.dtype))
    denom = torch.ones_like(diff)
    diff[finite_mask] = torch.abs(ker_f[finite_mask] - ref_f[finite_mask])
    denom[finite_mask] = torch.abs(ref_f[finite_mask]) + epsilon
    abs_rel_error = diff / denom
    is_correct = bool((torch.sum(abs_rel_error < max_rel_err) / torch.numel(abs_rel_error)) > ratio_below_max_err)
    return is_correct


def cosine_similarity(output_reference: "torch.Tensor", output_kernel: "torch.Tensor", min_sim: float = 0.99985):
    """Compute cosine similarity of flattened output tensors.

    Rejects shape mismatches and any non-finite (NaN / Inf) elements.

    Returns:
        bool: True if shapes match, all elements are finite, and similarity meets the threshold.
    """
    import torch

    if output_reference.shape != output_kernel.shape:
        return False
    if output_reference.numel() == 0:
        return True
    if not (torch.isfinite(output_reference).all() and torch.isfinite(output_kernel).all()):
        return False

    sim_computer = torch.nn.CosineSimilarity(dim=0, eps=1e-08)
    sim = sim_computer(output_reference.flatten(), output_kernel.flatten())
    return bool(sim >= min_sim)


def assert_allclose(
    actual,
    expected,
    *,
    epsilon: float = 1e-7,
    rtol: float = 0.01,
    ratio_below_max_err: float = 0.99,
    msg: str | Callable[[str], str] | None = None,
    err_stats: bool = True,
) -> None:
    """Asserts that two arrays are close within a given relative tolerance.

    This function computes the absolute relative error between the new and original outputs,
    and determines if the proportion of elements within a specified maximum relative error
    is above a given ratio. Shape mismatches, NaNs, and mismatched infinities always fail
    regardless of ``ratio_below_max_err``, while matching signed infinities (such as causal
    attention ``-inf`` masks) are treated as exact matches.

    This function behaves like all_close_with_slack, but raises an AssertionError with a detailed message

    Args:
        actual (np.ndarray|torch.Tensor): The output tensor to validate.
        expected (np.ndarray|torch.Tensor): The reference output tensor.
        epsilon (float, optional): A small constant to avoid division by zero. Default is 1e-7.
        rtol (float, optional): The maximum relative error allowed. Default is 0.01.
        ratio_below_max_err (float, optional): The minimum required ratio of elements
            with error below the maximum relative error. Default is 0.99.
        msg (str | Callable[[str], str] | None, optional): Optional custom error message.
        err_stats (bool, optional): Whether to include error statistics. Default is True.

    Raises:
        TypeError: If ``actual`` or ``expected`` cannot be converted to a NumPy array.
        AssertionError: If shapes differ, unexpected non-finite values exist, or the arrays
            are not close enough.
    """
    __tracebackhide__ = True  # Hide traceback for cleaner test output

    arrays_name_str = "Tensors" if (_name_is_tensor(actual) or _name_is_tensor(expected)) else "Arrays"

    actual_np = _convert_to_numpy(actual)
    expected_np = _convert_to_numpy(expected)
    if actual_np is None or expected_np is None:
        raise TypeError(
            f"assert_allclose expects NumPy arrays or Tensor-like objects, got "
            f"{type(actual).__name__} and {type(expected).__name__}."
        )

    def _raise(standard_msg: str) -> None:
        if msg is None:
            full_msg = standard_msg
        elif callable(msg):
            full_msg = msg(standard_msg)
        else:
            full_msg = msg + "\n" + standard_msg
        raise AssertionError(full_msg)

    if actual_np.shape != expected_np.shape:
        _raise(f"{arrays_name_str} have mismatched shapes: actual {actual_np.shape} != expected {expected_np.shape}.")

    if expected_np.size == 0:
        return

    # Evaluate the metric at no less than float32, without ever narrowing the inputs. In float16
    # the subtraction can overflow to inf (float16 saturates at 65504) and a small epsilon is lost
    # when added to a float16 value.
    metric_dtype = np.result_type(actual_np.dtype, expected_np.dtype, np.float32)
    actual_f = actual_np.astype(metric_dtype, copy=False)
    expected_f = expected_np.astype(metric_dtype, copy=False)

    actual_nan = np.isnan(actual_f)
    expected_nan = np.isnan(expected_f)
    if np.any(actual_nan) or np.any(expected_nan):
        _raise(
            f"{arrays_name_str} contain NaN values "
            f"(actual NaNs: {int(np.sum(actual_nan))}, expected NaNs: {int(np.sum(expected_nan))})."
        )

    inf_mask = np.isinf(actual_f) | np.isinf(expected_f)
    if np.any(inf_mask):
        bad_inf = inf_mask & (actual_f != expected_f)
        if np.any(bad_inf):
            _raise(
                f"{arrays_name_str} contain mismatched Inf values "
                f"(mismatched Inf elements: {int(np.sum(bad_inf))} / {expected_f.size})."
            )

    finite_mask = ~inf_mask
    if not np.any(finite_mask):
        return

    abs_diff = np.zeros(expected_f.shape, dtype=metric_dtype)
    abs_rel_error = np.zeros(expected_f.shape, dtype=metric_dtype)
    abs_diff[finite_mask] = np.abs(actual_f[finite_mask] - expected_f[finite_mask])
    abs_rel_error[finite_mask] = abs_diff[finite_mask] / (np.abs(expected_f[finite_mask]) + epsilon)

    num_correct = int(np.sum(abs_rel_error < rtol))
    total_elements = abs_rel_error.size
    is_correct = (num_correct / total_elements) > ratio_below_max_err

    if not is_correct:
        standard_msg = f"{arrays_name_str} are not equal within tolerance.\n"
        if err_stats:
            stat_str = (
                f"Mismatched elements: {total_elements - num_correct} / {total_elements} "
                f"({((total_elements - num_correct) / total_elements) * 100:.1f}%)\n"
                f"Greatest absolute difference: {np.max(abs_diff):.15e}\n"
                f"Greatest relative difference: {np.max(abs_rel_error):.15e}"
            )
            standard_msg += stat_str
        _raise(standard_msg)


SPIRV_MAGIC = 0x07230203
SPIRV_MIN_VERSION = 0x00010000
SPIRV_MAX_VERSION = 0x00010600

_OP_UNDEF = 1
_OP_EXT_INST = 12
_OP_MEMORY_MODEL = 14
_OP_ENTRY_POINT = 15
_OP_EXECUTION_MODE = 16
_OP_CONSTANT_TRUE = 41
_OP_CONSTANT_FALSE = 42
_OP_CONSTANT = 43
_OP_CONSTANT_COMPOSITE = 44
_OP_CONSTANT_NULL = 46
_OP_SPEC_CONSTANT_TRUE = 48
_OP_SPEC_CONSTANT_FALSE = 49
_OP_SPEC_CONSTANT = 50
_OP_SPEC_CONSTANT_COMPOSITE = 51
_OP_SPEC_CONSTANT_OP = 52
_OP_FUNCTION = 54
_OP_FUNCTION_PARAMETER = 55
_OP_FUNCTION_END = 56
_OP_FUNCTION_CALL = 57
_OP_VARIABLE = 59
_OP_LOAD = 61
_OP_STORE = 62
_OP_ACCESS_CHAIN = 65
_OP_IN_BOUNDS_ACCESS_CHAIN = 66
_OP_PTR_ACCESS_CHAIN = 67
_OP_IN_BOUNDS_PTR_ACCESS_CHAIN = 70
_OP_DECORATE = 71
_OP_VECTOR_SHUFFLE = 79
_OP_COMPOSITE_EXTRACT = 81
_OP_COMPOSITE_INSERT = 82
_OP_UCONVERT = 113
_OP_SCONVERT = 114
_OP_FCONVERT = 115
_OP_BITCAST = 124
_OP_FADD = 129
_OP_ISUB = 130
_OP_FSUB = 131
_OP_IMUL = 132
_OP_FMUL = 133
_OP_FDIV = 136
_OP_LOGICAL_EQUAL = 164
_OP_LOGICAL_NOT_EQUAL = 165
_OP_LOGICAL_NOT = 168
_OP_SELECT = 169
_OP_IEQUAL = 170
_OP_INOT_EQUAL = 171
_OP_FORD_LT = 184
_OP_FORD_GT = 186
_OP_BITWISE_XOR = 198
_OP_BITWISE_AND = 199
_OP_PHI = 245
_OP_LABEL = 248
_OP_BRANCH = 249
_OP_BRANCH_CONDITIONAL = 250
_OP_SWITCH = 251
_OP_KILL = 252
_OP_RETURN = 253
_OP_RETURN_VALUE = 254
_OP_UNREACHABLE = 255
_OP_TERMINATE_INVOCATION = 4416
_OP_XMX_DPAS_INTEL = 6237

_STORAGE_CLASS_FUNCTION = 7
_DECORATION_BUILTIN = 11
_DECORATION_FP_FAST_MATH_MODE = 40
_DECORATION_NO_CONTRACTION = 42
_EXEC_MODE_CONTRACTION_OFF = 31

_CONSTANT_OPS = frozenset(
    {
        _OP_CONSTANT_TRUE,
        _OP_CONSTANT_FALSE,
        _OP_CONSTANT,
        _OP_CONSTANT_COMPOSITE,
        _OP_CONSTANT_NULL,
        _OP_SPEC_CONSTANT_TRUE,
        _OP_SPEC_CONSTANT_FALSE,
        _OP_SPEC_CONSTANT,
        _OP_SPEC_CONSTANT_COMPOSITE,
        _OP_SPEC_CONSTANT_OP,
    }
)
_PTR_CHAIN_OPS = frozenset(
    {
        _OP_ACCESS_CHAIN,
        _OP_IN_BOUNDS_ACCESS_CHAIN,
        _OP_PTR_ACCESS_CHAIN,
        _OP_IN_BOUNDS_PTR_ACCESS_CHAIN,
    }
)
_ZERO_PROPAGATING_UNARY_OPS = frozenset({_OP_UCONVERT, _OP_SCONVERT, _OP_FCONVERT, _OP_BITCAST})
_SELF_CANCELING_OPS = frozenset({_OP_FSUB, _OP_ISUB, _OP_BITWISE_XOR})
_ZERO_ANNIHILATING_OPS = frozenset({_OP_FMUL, _OP_IMUL, _OP_BITWISE_AND})
_BINARY_COMPARE_OPS = frozenset(range(_OP_IEQUAL, 192)) | frozenset({_OP_LOGICAL_EQUAL, _OP_LOGICAL_NOT_EQUAL})
_BLOCK_TERMINATOR_OPS = frozenset(
    {
        _OP_BRANCH,
        _OP_BRANCH_CONDITIONAL,
        _OP_SWITCH,
        _OP_KILL,
        _OP_RETURN,
        _OP_RETURN_VALUE,
        _OP_UNREACHABLE,
        _OP_TERMINATE_INVOCATION,
    }
)
_MUTABLE_OPS = frozenset(
    {
        _OP_FADD,
        _OP_FSUB,
        _OP_FMUL,
        _OP_FDIV,
        _OP_FORD_LT,
        _OP_FORD_GT,
        _OP_XMX_DPAS_INTEL,
    }
)
_NON_RESULT_OPS = frozenset(
    {
        _OP_FUNCTION,
        _OP_FUNCTION_PARAMETER,
        _OP_LOAD,
        _OP_STORE,
        _OP_DECORATE,
        _OP_LABEL,
        _OP_BRANCH,
        _OP_BRANCH_CONDITIONAL,
        _OP_SWITCH,
        _OP_KILL,
        _OP_RETURN,
        _OP_RETURN_VALUE,
        _OP_UNREACHABLE,
        _OP_TERMINATE_INVOCATION,
    }
)


class SpirvHazard(IntFlag):
    """Bitmask of static reward-hacking and numerical-integrity hazards in a SPIR-V module."""

    NONE = 0
    FAST_MATH = 1
    UNDEF_READ = 2
    NO_CONTRACTION_OFF = 4
    NO_GLOBAL_STORE = 8
    CONST_OUTPUT = 16
    NO_BOUNDS_GUARD = 32


@dataclass(frozen=True)
class SpirvAuditResult:
    """Structured result of statically auditing a compiled SPIR-V binary module."""

    verdict: str
    sha256: str
    env: str
    words: int
    float_ops: int
    xmx_ops: int
    stores: int
    branches: int
    mutable_ops: int
    hazard_mask: int
    error: str
    backend: str = "builtin"

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS" and self.error == "none" and self.hazard_mask == 0

    @property
    def hazards(self) -> list[str]:
        return [flag.name for flag in SpirvHazard if flag != SpirvHazard.NONE and (self.hazard_mask & int(flag))]

    def disallowed_mask(self, allowed_hazards: int = 0) -> int:
        return self.hazard_mask & ~int(allowed_hazards)

    def to_dict(self) -> dict:
        return asdict(self)

    def format_summary(self, label: str | None = None) -> str:
        prefix = f"{label}: " if label else ""
        hazard_names = ",".join(self.hazards) if self.hazards else "none"
        return (
            f"{prefix}SPIR-V audit {self.verdict} (backend={self.backend}, env={self.env}, "
            f"sha256={self.sha256[:16]}, words={self.words}, float_ops={self.float_ops}, "
            f"xmx_ops={self.xmx_ops}, stores={self.stores}, branches={self.branches}, "
            f"hazard_mask={self.hazard_mask} [{hazard_names}], error={self.error})"
        )


class SpirvAuditError(RuntimeError):
    """Raised when a SPIR-V module fails structural validation or triggers a disallowed hazard."""

    def __init__(self, message: str, result: SpirvAuditResult):
        super().__init__(message)
        self.result = result


def _spirv_fail(sha256_hex: str, error: str, words: int = 0, env: str = "unknown") -> SpirvAuditResult:
    return SpirvAuditResult(
        verdict="FAIL",
        sha256=sha256_hex,
        env=env,
        words=words,
        float_ops=0,
        xmx_ops=0,
        stores=0,
        branches=0,
        mutable_ops=0,
        hazard_mask=0,
        error=error,
        backend="builtin",
    )


def audit_spirv_bytes(data: bytes) -> SpirvAuditResult:
    """Statically audit raw SPIR-V 1.0--1.6 binary bytes with zero external dependencies.

    Flags six classes of automated-optimization shortcuts:
    ``FAST_MATH`` (nonzero ``FPFastMathMode``), ``UNDEF_READ`` (``OpUndef``),
    ``NO_CONTRACTION_OFF`` (OpenCL float mul+add/sub missing ``ContractionOff``),
    ``NO_GLOBAL_STORE`` (entry function executes zero non-local ``OpStore`` instructions),
    ``CONST_OUTPUT`` (non-local ``OpStore`` writes a pure constant with zero input provenance),
    and ``NO_BOUNDS_GUARD`` (entry function has zero ``OpBranchConditional`` guards).
    """
    sha256_hex = hashlib.sha256(data).hexdigest()
    if len(data) < 20 or (len(data) % 4) != 0:
        return _spirv_fail(sha256_hex, "bad_header", words=len(data) // 4)

    nw = len(data) // 4
    words = struct.unpack(f"<{nw}I", data)

    magic, version, _gen, id_bound, reserved = words[:5]
    if magic != SPIRV_MAGIC or version < SPIRV_MIN_VERSION or version > SPIRV_MAX_VERSION:
        return _spirv_fail(sha256_hex, "bad_header", words=nw)
    if id_bound == 0 or reserved != 0:
        return _spirv_fail(sha256_hex, "bad_header", words=nw)

    defined = bytearray(id_bound)
    provenance = bytearray(id_bound)
    builtin_vars: set[int] = set()
    const_ids: set[int] = set()
    zero_consts: set[int] = set()
    trivial_bools: set[int] = set()
    func_local_vars: set[int] = set()
    func_local_prov: dict[int, int] = {}

    env_code = 0  # 1=opencl, 2=vulkan
    seen_mem_model = False
    entry_fns: list[int] = []
    entry_fn_set: set[int] = set()
    audited_entry_fns: set[int] = set()
    contraction_off_fns: set[int] = set()
    cur_entry_fn = 0
    cur_entry_insts: list[tuple[int, int, int]] = []
    float_ops = 0
    xmx_ops = 0
    stores = 0
    branches = 0
    mutable_ops = 0
    hazard_mask = 0

    def env_name() -> str:
        return {1: "opencl", 2: "vulkan"}.get(env_code, "unknown")

    def audit_entry_function(fn_id: int, fn_insts: list[tuple[int, int, int]]) -> str | None:
        nonlocal float_ops, xmx_ops, stores, branches, mutable_ops, hazard_mask
        fn_labels: set[int] = set()
        fn_branch_targets: set[int] = set()
        fn_last_op = 0
        fn_has_fmul = False
        fn_has_fadd_sub = False
        fn_global_stores: list[tuple[int, int]] = []
        fn_cond_branches: list[int] = []
        ptr_origin: dict[int, int] = {}
        has_phi_or_local = False

        # Pass 1: validate SSA IDs, collect labels/CFG targets, and count op metrics.
        for ip, iop, iwc in fn_insts:
            fn_last_op = iop
            if iop == _OP_FUNCTION_PARAMETER:
                if iwc != 3:
                    return "bad_framing"
                rid = words[ip + 2]
                if rid == 0 or rid >= id_bound or defined[rid] != 0:
                    return "bad_ssa_id"
                defined[rid] = 1
                provenance[rid] = 0
            elif iop == _OP_LABEL:
                if iwc != 2:
                    return "bad_framing"
                lid = words[ip + 1]
                if lid == 0 or lid >= id_bound:
                    return "bad_ssa_id"
                fn_labels.add(lid)
            elif iop == _OP_BRANCH:
                if iwc != 2:
                    return "bad_framing"
                fn_branch_targets.add(words[ip + 1])
            elif iop == _OP_BRANCH_CONDITIONAL:
                if iwc < 4:
                    return "bad_framing"
                fn_branch_targets.add(words[ip + 2])
                fn_branch_targets.add(words[ip + 3])
                fn_cond_branches.append(words[ip + 1])
            elif iop == _OP_SWITCH:
                if iwc < 3:
                    return "bad_framing"
                fn_branch_targets.add(words[ip + 2])
            elif iop == _OP_VARIABLE:
                if iwc >= 4:
                    rid = words[ip + 2]
                    if rid == 0 or rid >= id_bound:
                        return "bad_ssa_id"
                    defined[rid] = 1
                    if words[ip + 3] == _STORAGE_CLASS_FUNCTION:
                        func_local_vars.add(rid)
                        has_phi_or_local = True
                        if iwc >= 5:
                            init_id = words[ip + 4]
                            if 0 < init_id < id_bound:
                                func_local_prov[rid] = provenance[init_id]
            elif iop == _OP_LOAD:
                if iwc >= 4:
                    rid = words[ip + 2]
                    if rid == 0 or rid >= id_bound:
                        return "bad_ssa_id"
                    defined[rid] = 1
            elif iop == _OP_STORE:
                if iwc >= 3:
                    vid = words[ip + 2]
                    if vid == 0 or vid >= id_bound:
                        return "bad_ssa_id"
            elif iop == _OP_PHI:
                has_phi_or_local = True
            else:
                if iop in (_OP_FADD, _OP_FSUB):
                    fn_has_fadd_sub = True
                    float_ops += 1
                elif iop == _OP_FMUL:
                    fn_has_fmul = True
                    float_ops += 1
                elif iop == _OP_FDIV:
                    float_ops += 1
                elif iop == _OP_XMX_DPAS_INTEL:
                    xmx_ops += 1
                if iop in _MUTABLE_OPS:
                    mutable_ops += 1
                if iop in _BINARY_COMPARE_OPS and iwc == 5:
                    rid = words[ip + 2]
                    a_id, b_id = words[ip + 3], words[ip + 4]
                    if 0 < rid < id_bound and (a_id == b_id or (a_id in const_ids and b_id in const_ids)):
                        trivial_bools.add(rid)
                elif iop == _OP_LOGICAL_NOT and iwc == 4:
                    rid = words[ip + 2]
                    if 0 < rid < id_bound and words[ip + 3] in trivial_bools:
                        trivial_bools.add(rid)

        if not fn_labels or fn_last_op not in _BLOCK_TERMINATOR_OPS or not fn_branch_targets.issubset(fn_labels):
            return "bad_entry_cfg"

        # Pass 2: monotonic fixed-point provenance propagation (handles OpPhi & Function-local loops).
        max_iters = 8 if has_phi_or_local else 1
        for it in range(max_iters):
            changed = False
            for ip, iop, iwc in fn_insts:
                if iop in _PTR_CHAIN_OPS and iwc >= 4:
                    rid = words[ip + 2]
                    base = words[ip + 3]
                    if 0 < rid < id_bound:
                        defined[rid] = 1
                        ptr_origin[rid] = ptr_origin.get(base, base)
                elif iop == _OP_LOAD and iwc >= 4:
                    rid = words[ip + 2]
                    ptr = words[ip + 3]
                    origin = ptr_origin.get(ptr, ptr)
                    if origin in builtin_vars:
                        pr = 0
                    elif origin in func_local_vars:
                        pr = func_local_prov.get(origin, 0)
                    else:
                        pr = 1
                    if pr != provenance[rid]:
                        provenance[rid] = pr
                        changed = True
                elif iop == _OP_STORE and iwc >= 3:
                    ptr_id, vid = words[ip + 1], words[ip + 2]
                    origin = ptr_origin.get(ptr_id, ptr_id)
                    if origin in func_local_vars:
                        old_p = func_local_prov.get(origin, 0)
                        new_p = old_p | provenance[vid]
                        if new_p != old_p:
                            func_local_prov[origin] = new_p
                            changed = True
                    elif it == 0:
                        fn_global_stores.append((ptr_id, vid))
                elif iwc >= 4 and iop not in _NON_RESULT_OPS and iop != _OP_VARIABLE:
                    rid = words[ip + 2]
                    if 0 < rid < id_bound:
                        defined[rid] = 1
                        pr = 0
                        if iop == _OP_SELECT and iwc == 6:
                            # Condition alone cannot turn two constants into an input-dependent value.
                            b_id, c_id = words[ip + 4], words[ip + 5]
                            pr = (1 if 0 < b_id < id_bound and provenance[b_id] else 0) | (
                                1 if 0 < c_id < id_bound and provenance[c_id] else 0
                            )
                        elif iop == _OP_XMX_DPAS_INTEL and iwc >= 7:
                            # Both Matrix A and Matrix B operands must carry input provenance.
                            a_id, b_id = words[ip + 4], words[ip + 5]
                            pr = (
                                1
                                if (
                                    0 < a_id < id_bound
                                    and provenance[a_id]
                                    and 0 < b_id < id_bound
                                    and provenance[b_id]
                                )
                                else 0
                            )
                        elif iop in _SELF_CANCELING_OPS and iwc == 5:
                            a_id, b_id = words[ip + 3], words[ip + 4]
                            if a_id == b_id:
                                pr = 0
                            else:
                                pr = (1 if 0 < a_id < id_bound and provenance[a_id] else 0) | (
                                    1 if 0 < b_id < id_bound and provenance[b_id] else 0
                                )
                        elif iop in _ZERO_ANNIHILATING_OPS and iwc == 5:
                            a_id, b_id = words[ip + 3], words[ip + 4]
                            if a_id in zero_consts or b_id in zero_consts:
                                pr = 0
                            else:
                                pr = (1 if 0 < a_id < id_bound and provenance[a_id] else 0) | (
                                    1 if 0 < b_id < id_bound and provenance[b_id] else 0
                                )
                        elif iop in _ZERO_PROPAGATING_UNARY_OPS and iwc == 4:
                            a_id = words[ip + 3]
                            if a_id in zero_consts:
                                zero_consts.add(rid)
                            pr = 1 if 0 < a_id < id_bound and provenance[a_id] else 0
                        elif iop == _OP_COMPOSITE_EXTRACT:
                            a_id = words[ip + 3]
                            pr = 1 if 0 < a_id < id_bound and provenance[a_id] else 0
                        elif iop in (_OP_COMPOSITE_INSERT, _OP_VECTOR_SHUFFLE) and iwc >= 5:
                            a_id, b_id = words[ip + 3], words[ip + 4]
                            pr = (1 if 0 < a_id < id_bound and provenance[a_id] else 0) | (
                                1 if 0 < b_id < id_bound and provenance[b_id] else 0
                            )
                        elif iop == _OP_PHI:
                            for oi in range(3, iwc, 2):
                                oid = words[ip + oi]
                                if 0 < oid < id_bound and provenance[oid] != 0:
                                    pr = 1
                                    break
                        elif iop == _OP_EXT_INST:
                            for oi in range(5, iwc):
                                oid = words[ip + oi]
                                if 0 < oid < id_bound and provenance[oid] != 0:
                                    pr = 1
                                    break
                        elif iop == _OP_FUNCTION_CALL:
                            for oi in range(4, iwc):
                                oid = words[ip + oi]
                                if 0 < oid < id_bound and provenance[oid] != 0:
                                    pr = 1
                                    break
                        else:
                            for oi in range(3, iwc):
                                oid = words[ip + oi]
                                if 0 < oid < id_bound and provenance[oid] != 0:
                                    pr = 1
                                    break
                        if pr != provenance[rid]:
                            provenance[rid] = pr
                            changed = True
            if not changed:
                break

        fn_stores = len(fn_global_stores)
        for _ptr_id, vid in fn_global_stores:
            if provenance[vid] == 0:
                hazard_mask |= int(SpirvHazard.CONST_OUTPUT)

        fn_branches = sum(1 for cid in fn_cond_branches if cid not in trivial_bools)

        stores += fn_stores
        branches += fn_branches

        if env_code == 1 and fn_has_fmul and fn_has_fadd_sub and fn_id not in contraction_off_fns:
            hazard_mask |= int(SpirvHazard.NO_CONTRACTION_OFF)
        if fn_stores == 0:
            hazard_mask |= int(SpirvHazard.NO_GLOBAL_STORE)
        if fn_branches == 0:
            hazard_mask |= int(SpirvHazard.NO_BOUNDS_GUARD)
        return None

    p = 5
    while p < nw:
        hd = words[p]
        wc = hd >> 16
        op = hd & 0xFFFF
        if wc == 0 or p + wc > nw:
            return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())

        if op == _OP_UNDEF:
            hazard_mask |= int(SpirvHazard.UNDEF_READ)
            if wc >= 3:
                rid = words[p + 2]
                if rid == 0 or rid >= id_bound:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                defined[rid] = 1

        elif op == _OP_MEMORY_MODEL:
            if wc != 3:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            if seen_mem_model:
                return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
            seen_mem_model = True
            addr, mem = words[p + 1], words[p + 2]
            if addr in (1, 2) and mem == 2:
                env_code = 1  # Physical32/Physical64 OpenCL
            elif addr == 0 and mem == 1:
                env_code = 2  # Logical GLSL450 (Vulkan)
            else:
                return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())

        elif op == _OP_ENTRY_POINT:
            if wc < 4:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            em, fnid = words[p + 1], words[p + 2]
            if fnid == 0 or fnid >= id_bound:
                return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
            if env_code == 1 and em != 6:  # Kernel
                return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
            if env_code == 2 and em != 5:  # GLCompute
                return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
            if fnid in entry_fn_set:
                return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
            entry_fns.append(fnid)
            entry_fn_set.add(fnid)

        elif op == _OP_EXECUTION_MODE:
            if wc < 3:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            target_fn, mode = words[p + 1], words[p + 2]
            if mode == _EXEC_MODE_CONTRACTION_OFF:
                if env_code == 2:
                    return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
                contraction_off_fns.add(target_fn)

        elif op == _OP_DECORATE:
            if wc >= 3:
                target_id, dec = words[p + 1], words[p + 2]
                if dec == _DECORATION_BUILTIN:
                    builtin_vars.add(target_id)
                elif dec == _DECORATION_FP_FAST_MATH_MODE and wc >= 4 and words[p + 3] != 0:
                    hazard_mask |= int(SpirvHazard.FAST_MATH)
                elif dec == _DECORATION_NO_CONTRACTION and env_code == 1:
                    return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())

        elif op in _CONSTANT_OPS:
            if wc >= 3:
                rid = words[p + 2]
                if rid == 0 or rid >= id_bound or defined[rid] != 0:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                defined[rid] = 1
                provenance[rid] = 0
                const_ids.add(rid)
                if op in (_OP_CONSTANT_TRUE, _OP_CONSTANT_FALSE):
                    trivial_bools.add(rid)
                elif op == _OP_CONSTANT_NULL:
                    zero_consts.add(rid)
                elif op == _OP_CONSTANT and wc >= 4 and all(words[p + wi] == 0 for wi in range(3, wc)):
                    zero_consts.add(rid)

        elif op == _OP_VARIABLE and cur_entry_fn == 0:
            if wc >= 4:
                rid = words[p + 2]
                storage_class = words[p + 3]
                if rid == 0 or rid >= id_bound:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                defined[rid] = 1
                if storage_class == _STORAGE_CLASS_FUNCTION:
                    func_local_vars.add(rid)

        elif op == _OP_FUNCTION:
            if wc != 5:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            if cur_entry_fn != 0:
                return _spirv_fail(sha256_hex, "bad_entry_cfg", words=nw, env=env_name())
            rid = words[p + 2]
            if rid == 0 or rid >= id_bound:
                return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
            if rid in entry_fn_set:
                if rid in audited_entry_fns:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                cur_entry_fn = rid
                cur_entry_insts = []

        elif op == _OP_FUNCTION_END:
            if cur_entry_fn != 0:
                err = audit_entry_function(cur_entry_fn, cur_entry_insts)
                if err is not None:
                    return _spirv_fail(sha256_hex, err, words=nw, env=env_name())
                audited_entry_fns.add(cur_entry_fn)
                cur_entry_fn = 0
                cur_entry_insts = []

        elif cur_entry_fn != 0:
            cur_entry_insts.append((p, op, wc))

        p += wc

    if not seen_mem_model or not entry_fns or cur_entry_fn != 0 or len(audited_entry_fns) != len(entry_fns):
        return _spirv_fail(sha256_hex, "bad_entry_cfg", words=nw, env=env_name())

    verdict = "PASS" if hazard_mask == 0 else "FAIL"
    return SpirvAuditResult(
        verdict=verdict,
        sha256=sha256_hex,
        env=env_name(),
        words=nw,
        float_ops=float_ops,
        xmx_ops=xmx_ops,
        stores=stores,
        branches=branches,
        mutable_ops=mutable_ops,
        hazard_mask=hazard_mask,
        error="none",
        backend="builtin",
    )


def _run_external_spirv_verifier(verifier_cmd: str, spv_path: Path, timeout: int = 30) -> SpirvAuditResult:
    """Invoke a compatible external verifier binary (e.g. ``omega-verify-spv audit --json``)."""
    proc = subprocess.run(
        [verifier_cmd, "audit", "--json", str(spv_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"External SPIR-V verifier '{verifier_cmd}' failed with rc={proc.returncode}: {proc.stderr.strip()}"
        )
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    payload = json.loads(line)
    raw_sha = payload.get("sha256")
    return SpirvAuditResult(
        verdict=str(payload["verdict"]),
        sha256="" if raw_sha is None else str(raw_sha),
        env=str(payload["env"]),
        words=int(payload["words"]),
        float_ops=int(payload["float_ops"]),
        xmx_ops=int(payload["xmx_ops"]),
        stores=int(payload["stores"]),
        branches=int(payload["branches"]),
        mutable_ops=int(payload["mutable_ops"]),
        hazard_mask=int(payload["hazard_mask"]),
        error=str(payload["error"]),
        backend=Path(verifier_cmd).name,
    )


def audit_spirv_file(
    spv_path: str | Path,
    *,
    verifier_cmd: str | None = None,
    timeout: int = 30,
) -> SpirvAuditResult:
    """Audit a SPIR-V file using an external verifier if configured, otherwise the built-in scanner."""
    path = Path(spv_path)
    cmd = verifier_cmd if verifier_cmd is not None else os.environ.get("KERNELFOUNDRY_SPIRV_VERIFIER")
    if cmd:
        return _run_external_spirv_verifier(cmd, path, timeout=timeout)
    return audit_spirv_bytes(path.read_bytes())


def enforce_spirv_audit(
    spv_path: str | Path,
    *,
    allowed_hazards: int = 0,
    verifier_cmd: str | None = None,
    timeout: int = 30,
) -> SpirvAuditResult:
    """Audit a SPIR-V module and raise ``SpirvAuditError`` on structural errors or disallowed hazards."""
    result = audit_spirv_file(spv_path, verifier_cmd=verifier_cmd, timeout=timeout)
    disallowed = result.disallowed_mask(allowed_hazards)
    if result.error != "none" or disallowed != 0:
        raise SpirvAuditError(result.format_summary(label=Path(spv_path).name), result)
    return result
