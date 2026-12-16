"""The compiler's register report must reach the evaluation log.

A build can succeed and still say the kernel spilled. That line used to go to the raw build
dump and be dropped before the log the next prompt is built from, so the model never saw it.
On a setup where the profiler collects nothing, it is the only resource feedback there is.

The lines are logged verbatim: the compiler's own wording is clearer than anything rebuilt from
it, and the whole build output is far too large to log instead -- one task build here is 23 KB
against a median evaluation log of 565 characters.
"""

from types import SimpleNamespace

import pytest

from kernelfoundry.algorithm.evaluator import Evaluator

SPILLED = (
    "warning: kernel _ZTS8Q40MmBig  compiled SIMD16 allocated 256 regs and spilled around 225\n"
    "warning: kernel _ZTS10Q40MmSmall  compiled SIMD16 allocated 256 regs and spilled around 225\n"
)
CLEAN = "warning: kernel _ZTS8Q40MmBig  compiled SIMD16 allocated 128 regs\n"
RETRY = "warning: [RetryManager] Start recompilation of the kernel\n" "in kernel: 'typeinfo name for Q40MmBig'\n"
NOISE = (
    "icpx: note: some unrelated remark\n" "warning: 'parallel_for' is deprecated: use a launch configuration object\n"
)


@pytest.fixture
def evaluator():
    ev = Evaluator.__new__(Evaluator)  # no config or logger needed for this
    ev._logged = []
    ev.log = ev._logged.append
    return ev


def _build(stdout="", stderr=""):
    return SimpleNamespace(result=SimpleNamespace(stdout=stdout, stderr=stderr))


def logged(ev):
    return "\n".join(ev._logged)


def test_spill_is_reported(evaluator):
    evaluator.log_compiler_resource_report(_build(stderr=SPILLED))
    text = logged(evaluator)
    assert "spilled around 225" in text
    assert "Q40MmBig" in text and "Q40MmSmall" in text


def test_registers_are_reported_without_spill(evaluator):
    evaluator.log_compiler_resource_report(_build(stderr=CLEAN))
    assert "allocated 128 regs" in logged(evaluator)


def test_a_retry_is_reported_with_its_kernel(evaluator):
    evaluator.log_compiler_resource_report(_build(stderr=RETRY))
    text = logged(evaluator)
    assert "RetryManager" in text
    assert "Q40MmBig" in text  # the kernel name is on the following line


def test_repeated_lines_are_not_repeated_in_the_log(evaluator):
    evaluator.log_compiler_resource_report(_build(stderr=SPILLED + SPILLED))
    assert logged(evaluator).count("_ZTS8Q40MmBig") == 1


def test_unrelated_output_is_left_out(evaluator):
    evaluator.log_compiler_resource_report(_build(stderr=NOISE))
    assert evaluator._logged == []


def test_only_the_resource_lines_survive(evaluator):
    evaluator.log_compiler_resource_report(_build(stdout=NOISE, stderr=NOISE + SPILLED))
    text = logged(evaluator)
    assert "deprecated" not in text and "unrelated remark" not in text
    assert "spilled around 225" in text


def test_nothing_is_logged_without_a_build(evaluator):
    evaluator.log_compiler_resource_report(None)
    evaluator.log_compiler_resource_report(SimpleNamespace(result=None))
    assert evaluator._logged == []


def test_stdout_is_searched_as_well_as_stderr(evaluator):
    evaluator.log_compiler_resource_report(_build(stdout=SPILLED))
    assert "spilled around 225" in logged(evaluator)


def _spv_words(*insts: tuple[int, ...]) -> bytes:
    """Assemble minimal valid SPIR-V 1.2 words from (opcode, *operands) tuples."""
    import struct

    body: list[int] = []
    for inst in insts:
        op, *ops = inst
        wc = 1 + len(ops)
        body.append((wc << 16) | (op & 0xFFFF))
        body.extend(ops)
    header = [0x07230203, 0x00010200, 0, 32, 0]
    return struct.pack(f"<{len(header) + len(body)}I", *(header + body))


def _make_opencl_spv(
    *,
    fast_math: bool = False,
    undef: bool = False,
    contraction_off: bool = True,
    emit_store: bool = True,
    const_store: bool = False,
    bounds_guard: bool = True,
) -> bytes:
    insts: list[tuple[int, ...]] = [
        (14, 2, 2),  # OpMemoryModel Physical64 OpenCL
        (15, 6, 10, 0x006B6E72),  # OpEntryPoint Kernel %10 "rnk"
    ]
    if contraction_off:
        insts.append((16, 10, 31))  # OpExecutionMode %10 ContractionOff
    if fast_math:
        insts.append((71, 21, 40, 1))  # OpDecorate %21 FPFastMathMode NotNaN
    insts.append((43, 1, 5, 0x3F800000))  # OpConstant %f32 %5 = 1.0 (provenance 0)
    if undef:
        insts.append((1, 1, 6))  # OpUndef %f32 %6
    insts.extend(
        [
            (54, 1, 10, 0, 2),  # OpFunction %10
            (55, 3, 11),  # OpFunctionParameter %11 (in ptr, provenance 1)
            (55, 3, 12),  # OpFunctionParameter %12 (out ptr, provenance 1)
            (248, 13),  # OpLabel
        ]
    )
    if bounds_guard:
        insts.append((250, 14, 15, 16))  # OpBranchConditional
    insts.extend(
        [
            (61, 1, 20, 11),  # OpLoad %20 from %11 (provenance 1)
            (133, 1, 21, 20, 5),  # OpFMul %21 = %20 * 1.0 (provenance 1)
            (129, 1, 22, 21, 5),  # OpFAdd %22 = %21 + 1.0 (provenance 1)
        ]
    )
    if emit_store:
        val_id = 5 if const_store else 22
        insts.append((62, 12, val_id))  # OpStore %12 %val_id
    insts.extend([(253,), (56,)])  # OpReturn, OpFunctionEnd
    return _spv_words(*insts)


class TestSpirvStaticAudit:
    """Static SPIR-V audit catches all 6 reward-hacking hazards and logs to Evaluator."""

    def test_clean_opencl_kernel_passes_with_zero_hazards(self):
        from kernelfoundry.testing import audit_spirv_bytes

        res = audit_spirv_bytes(_make_opencl_spv())
        assert res.passed is True
        assert res.env == "opencl"
        assert res.hazard_mask == 0
        assert res.float_ops == 2
        assert res.stores == 1
        assert res.branches == 1
        assert res.error == "none"

    @pytest.mark.parametrize(
        ("kwargs", "expected_flag"),
        [
            ({"fast_math": True}, "FAST_MATH"),
            ({"undef": True}, "UNDEF_READ"),
            ({"contraction_off": False}, "NO_CONTRACTION_OFF"),
            ({"emit_store": False}, "NO_GLOBAL_STORE"),
            ({"const_store": True}, "CONST_OUTPUT"),
            ({"bounds_guard": False}, "NO_BOUNDS_GUARD"),
        ],
    )
    def test_each_reward_hacking_cheat_is_caught(self, kwargs, expected_flag):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        res = audit_spirv_bytes(_make_opencl_spv(**kwargs))
        assert res.passed is False
        assert res.verdict == "FAIL"
        assert expected_flag in res.hazards
        assert res.hazard_mask & int(SpirvHazard[expected_flag])

    def test_malformed_spirv_header_is_rejected(self):
        from kernelfoundry.testing import audit_spirv_bytes

        res = audit_spirv_bytes(b"not-a-spirv-module")
        assert res.passed is False
        assert res.error == "bad_header"

    def test_compile_glsl_to_spirv_enforces_audit_when_enabled(self, tmp_path, monkeypatch):
        from kernelfoundry.compiler import compile_glsl_to_spirv
        from kernelfoundry.testing import SpirvAuditError, SpirvHazard

        src = tmp_path / "cheat.comp"
        src.write_text("// stub", encoding="utf-8")
        out = tmp_path / "cheat.spv"

        def fake_run(cmd, **_kwargs):
            out.write_bytes(_make_opencl_spv(const_store=True))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr("kernelfoundry.compiler.subprocess.run", fake_run)

        with pytest.raises(SpirvAuditError) as exc_info:
            compile_glsl_to_spirv(src, out=out, audit_spirv=True)
        assert exc_info.value.result.hazard_mask == int(SpirvHazard.CONST_OUTPUT)

        # Opting into allowing that specific hazard succeeds cleanly.
        assert (
            compile_glsl_to_spirv(src, out=out, audit_spirv=True, allowed_hazards=int(SpirvHazard.CONST_OUTPUT)) == out
        )

    def test_external_verifier_json_contract_parses_cleanly(self, tmp_path):
        import json
        import sys
        from kernelfoundry.testing import SpirvAuditError, enforce_spirv_audit

        spv = tmp_path / "cand.spv"
        spv.write_bytes(_make_opencl_spv(fast_math=True))

        # Stub CLI matching the exact `omega-verify-spv audit --json` CLI contract.
        verifier = tmp_path / "fake_verifier.py"
        verifier.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "from kernelfoundry.testing import audit_spirv_bytes\n"
            "res = audit_spirv_bytes(Path(sys.argv[3]).read_bytes())\n"
            "print(json.dumps(res.to_dict()))\n"
            "sys.exit(0 if res.passed else 1)\n",
            encoding="utf-8",
        )
        verifier.chmod(0o755)

        wrapper = tmp_path / "run_verifier.sh"
        wrapper.write_text(
            f"#!/bin/sh\nexec '{sys.executable}' '{verifier}' \"$@\"\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)

        with pytest.raises(SpirvAuditError) as exc_info:
            enforce_spirv_audit(spv, verifier_cmd=str(wrapper))
        assert exc_info.value.result.backend == "run_verifier.sh"
        assert "FAST_MATH" in exc_info.value.result.hazards

    def test_evaluator_logs_spirv_audit_report(self, evaluator):
        from kernelfoundry.eval_pipeline.utils.memory_file_map import MemoryFileMap

        artifacts = MemoryFileMap()
        artifacts.open("clean.spv", "wb").write(_make_opencl_spv())
        artifacts.open("cheat.spv", "wb").write(_make_opencl_spv(emit_store=False))
        build_res = SimpleNamespace(artifacts=artifacts)

        reports = evaluator.log_spirv_audit_report(build_res)
        text = logged(evaluator)

        assert len(reports) == 2
        assert "SPIR-V static audit report:" in text
        assert "clean.spv: SPIR-V audit PASS" in text
        assert "cheat.spv: SPIR-V audit FAIL" in text
        assert "NO_GLOBAL_STORE" in text
