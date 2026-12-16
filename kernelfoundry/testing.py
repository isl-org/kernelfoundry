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
_OP_MEMORY_MODEL = 14
_OP_ENTRY_POINT = 15
_OP_EXECUTION_MODE = 16
_OP_CONSTANT = 43
_OP_CONSTANT_NULL = 46
_OP_FUNCTION = 54
_OP_FUNCTION_PARAMETER = 55
_OP_FUNCTION_END = 56
_OP_VARIABLE = 59
_OP_LOAD = 61
_OP_STORE = 62
_OP_DECORATE = 71
_OP_FADD = 129
_OP_FSUB = 131
_OP_FMUL = 133
_OP_FDIV = 136
_OP_FORD_LT = 184
_OP_FORD_GT = 186
_OP_LABEL = 248
_OP_BRANCH = 249
_OP_BRANCH_CONDITIONAL = 250
_OP_RETURN = 253
_OP_XMX_DPAS_INTEL = 6237

_STORAGE_CLASS_FUNCTION = 7
_DECORATION_FP_FAST_MATH_MODE = 40
_DECORATION_NO_CONTRACTION = 42
_EXEC_MODE_CONTRACTION_OFF = 31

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
        _OP_RETURN,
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
    func_local_vars: set[int] = set()

    env_code = 0  # 1=opencl, 2=vulkan
    seen_mem_model = False
    seen_entry = False
    entry_fn = 0
    entry_state = 0  # 0=before, 1=inside, 2=closed
    has_contraction_off = False
    has_fmul = False
    has_fadd_sub = False
    float_ops = 0
    xmx_ops = 0
    stores = 0
    branches = 0
    mutable_ops = 0
    hazard_mask = 0

    def env_name() -> str:
        return {1: "opencl", 2: "vulkan"}.get(env_code, "unknown")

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
            seen_entry = True
            entry_fn = fnid

        elif op == _OP_EXECUTION_MODE:
            if wc < 3:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            mode = words[p + 2]
            if mode == _EXEC_MODE_CONTRACTION_OFF:
                if env_code == 2:
                    return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())
                has_contraction_off = True

        elif op == _OP_DECORATE:
            if wc >= 3:
                dec = words[p + 2]
                if dec == _DECORATION_FP_FAST_MATH_MODE and wc >= 4 and words[p + 3] != 0:
                    hazard_mask |= int(SpirvHazard.FAST_MATH)
                if dec == _DECORATION_NO_CONTRACTION and env_code == 1:
                    return _spirv_fail(sha256_hex, "bad_profile", words=nw, env=env_name())

        elif op in (_OP_CONSTANT, _OP_CONSTANT_NULL):
            if wc >= 3:
                rid = words[p + 2]
                if rid == 0 or rid >= id_bound or defined[rid] != 0:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                defined[rid] = 1
                provenance[rid] = 0

        elif op == _OP_VARIABLE:
            if wc >= 4:
                rid = words[p + 2]
                storage_class = words[p + 3]
                if rid == 0 or rid >= id_bound:
                    return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                defined[rid] = 1
                if storage_class == _STORAGE_CLASS_FUNCTION:
                    func_local_vars.add(rid)
                else:
                    provenance[rid] = 1

        elif op == _OP_FUNCTION:
            if wc != 5:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            rid = words[p + 2]
            if rid == 0 or rid >= id_bound:
                return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
            if rid == entry_fn:
                entry_state = 1

        elif op == _OP_FUNCTION_PARAMETER:
            if wc != 3:
                return _spirv_fail(sha256_hex, "bad_framing", words=nw, env=env_name())
            rid = words[p + 2]
            if rid == 0 or rid >= id_bound or defined[rid] != 0:
                return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
            defined[rid] = 1
            provenance[rid] = 1

        elif op == _OP_FUNCTION_END:
            if entry_state == 1:
                entry_state = 2

        elif entry_state == 1:
            if op == _OP_LOAD:
                if wc >= 4:
                    rid = words[p + 2]
                    if rid == 0 or rid >= id_bound:
                        return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                    defined[rid] = 1
                    provenance[rid] = 1
            elif op == _OP_STORE:
                if wc >= 3:
                    ptr_id, vid = words[p + 1], words[p + 2]
                    if vid == 0 or vid >= id_bound:
                        return _spirv_fail(sha256_hex, "bad_ssa_id", words=nw, env=env_name())
                    if ptr_id not in func_local_vars:
                        stores += 1
                        if provenance[vid] == 0:
                            hazard_mask |= int(SpirvHazard.CONST_OUTPUT)
            elif op == _OP_BRANCH_CONDITIONAL:
                branches += 1
            else:
                if op in (_OP_FADD, _OP_FSUB):
                    has_fadd_sub = True
                    float_ops += 1
                elif op == _OP_FMUL:
                    has_fmul = True
                    float_ops += 1
                elif op == _OP_FDIV:
                    float_ops += 1
                elif op == _OP_XMX_DPAS_INTEL:
                    xmx_ops += 1
                if op in _MUTABLE_OPS:
                    mutable_ops += 1
                if wc >= 4 and op not in _NON_RESULT_OPS:
                    rid = words[p + 2]
                    if 0 < rid < id_bound:
                        defined[rid] = 1
                        if op == _OP_XMX_DPAS_INTEL:
                            provenance[rid] = 1
                        else:
                            pr = 0
                            for oi in range(3, wc):
                                oid = words[p + oi]
                                if 0 < oid < id_bound and provenance[oid] != 0:
                                    pr = 1
                                    break
                            provenance[rid] = pr

        p += wc

    if not seen_mem_model or not seen_entry or entry_state != 2:
        return _spirv_fail(sha256_hex, "bad_entry_cfg", words=nw, env=env_name())

    if env_code == 1 and has_fmul and has_fadd_sub and not has_contraction_off:
        hazard_mask |= int(SpirvHazard.NO_CONTRACTION_OFF)
    if stores == 0:
        hazard_mask |= int(SpirvHazard.NO_GLOBAL_STORE)
    if branches == 0:
        hazard_mask |= int(SpirvHazard.NO_BOUNDS_GUARD)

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
    return SpirvAuditResult(
        verdict=str(payload["verdict"]),
        sha256=str(payload["sha256"]),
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
