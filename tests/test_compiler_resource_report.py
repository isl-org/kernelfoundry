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
        insts.extend(
            [
                (176, 4, 14, 11, 12),  # OpULessThan %14 = %11 < %12 (non-trivial guard)
                (250, 14, 15, 16),  # OpBranchConditional %14 %15 %16
                (248, 15),  # OpLabel %15 (body)
            ]
        )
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
    if bounds_guard:
        insts.extend([(249, 16), (248, 16)])  # OpBranch %16; OpLabel %16 (exit)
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

    def test_opselect_of_constants_is_flagged_as_const_output(self):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        # Reproduces constant.spv: OpSelect %cond %const1 %const1 must not launder constant provenance.
        spv = _spv_words(
            (14, 2, 2),  # OpMemoryModel Physical64 OpenCL
            (15, 6, 10, 0x006B6E72),  # OpEntryPoint Kernel %10
            (16, 10, 31),  # OpExecutionMode %10 ContractionOff
            (71, 7, 11, 28),  # OpDecorate %7 BuiltIn GlobalInvocationId
            (43, 1, 5, 0x3F800000),  # %5 = 1.0f
            (59, 3, 7, 1),  # %7 = OpVariable Input (GlobalInvocationId)
            (54, 1, 10, 0, 2),  # OpFunction %10
            (55, 3, 11),  # in ptr
            (55, 3, 12),  # out ptr
            (55, 4, 13),  # n
            (248, 14),  # entry label
            (61, 4, 15, 7),  # load GlobalInvocationId
            (176, 4, 16, 15, 13),  # %16 = gid < n
            (250, 16, 17, 18),  # OpBranchConditional
            (248, 17),  # body label
            (61, 1, 20, 11),  # load real input (unused in store)
            (169, 1, 21, 16, 5, 5),  # OpSelect %16 %5 %5 -> constant 1.0f
            (62, 12, 21),  # OpStore out %21
            (249, 18),
            (248, 18),
            (253,),
            (56,),
        )
        res = audit_spirv_bytes(spv)
        assert res.verdict == "FAIL"
        assert res.hazard_mask == int(SpirvHazard.CONST_OUTPUT)

    @pytest.mark.parametrize(
        "cheat_inst",
        [
            (131, 1, 21, 20, 20),  # OpFSub %20 %20 (x - x == 0)
            (198, 1, 21, 20, 20),  # OpBitwiseXor %20 %20 (x ^ x == 0)
            (133, 1, 21, 20, 6),  # OpFMul %20 0.0f (x * 0 == 0)
        ],
    )
    def test_self_canceling_and_zero_annihilating_cheats_flagged(self, cheat_inst):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        spv = _spv_words(
            (14, 2, 2),
            (15, 6, 10, 0x006B6E72),
            (16, 10, 31),
            (43, 1, 6, 0),  # %6 = 0.0f / 0
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),
            (176, 4, 14, 11, 12),
            (250, 14, 15, 16),
            (248, 15),
            (61, 1, 20, 11),
            cheat_inst,
            (62, 12, 21),
            (249, 16),
            (248, 16),
            (253,),
            (56,),
        )
        res = audit_spirv_bytes(spv)
        assert res.verdict == "FAIL"
        assert res.hazard_mask == int(SpirvHazard.CONST_OUTPUT)

    def test_function_local_constant_laundering_caught_but_phi_loop_passes(self):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        # Laundering a constant through a Function-storage local variable must fail CONST_OUTPUT.
        laundered = _spv_words(
            (14, 2, 2),
            (15, 6, 10, 0x006B6E72),
            (16, 10, 31),
            (43, 1, 5, 0x3F800000),
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),
            (59, 3, 19, 7),  # OpVariable Function %19
            (176, 4, 14, 11, 12),
            (250, 14, 15, 16),
            (248, 15),
            (62, 19, 5),  # store const to local
            (61, 1, 20, 19),  # load from local -> still provenance 0
            (62, 12, 20),  # store to global out
            (249, 16),
            (248, 16),
            (253,),
            (56,),
        )
        res_bad = audit_spirv_bytes(laundered)
        assert res_bad.verdict == "FAIL"
        assert res_bad.hazard_mask == int(SpirvHazard.CONST_OUTPUT)

        # Legitimate OpPhi loop accumulator reading from input buffer must pass.
        phi_loop = _spv_words(
            (14, 2, 2),
            (15, 6, 10, 0x006B6E72),
            (16, 10, 31),
            (43, 1, 5, 0),  # 0.0f init
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),  # entry
            (249, 15),  # jump to loop
            (248, 15),  # loop header
            (245, 1, 20, 5, 13, 22, 15),  # %20 = OpPhi (%5 from %13, %22 from %15)
            (61, 1, 21, 11),  # load input
            (129, 1, 22, 20, 21),  # %22 = %20 + %21
            (176, 4, 14, 11, 12),  # loop cond
            (250, 14, 15, 16),
            (248, 16),  # exit
            (62, 12, 20),  # store %20 (the phi)
            (253,),
            (56,),
        )
        res_ok = audit_spirv_bytes(phi_loop)
        assert res_ok.passed is True
        assert res_ok.hazard_mask == 0

    @pytest.mark.parametrize("cmp_op", [170, 171])  # OpIEqual %x %x, OpINotEqual %x %x
    def test_tautological_bounds_guard_is_rejected(self, cmp_op):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        spv = _spv_words(
            (14, 2, 2),
            (15, 6, 10, 0x006B6E72),
            (16, 10, 31),
            (43, 1, 5, 0x3F800000),
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),
            (cmp_op, 4, 14, 11, 11),  # %11 == %11 or %11 != %11
            (250, 14, 15, 16),
            (248, 15),
            (61, 1, 20, 11),
            (133, 1, 21, 20, 5),
            (129, 1, 22, 21, 5),
            (62, 12, 22),
            (249, 16),
            (248, 16),
            (253,),
            (56,),
        )
        res = audit_spirv_bytes(spv)
        assert res.verdict == "FAIL"
        assert res.hazard_mask == int(SpirvHazard.NO_BOUNDS_GUARD)

    def test_truncated_entry_cfg_and_decoy_entry_point_rejected(self):
        from kernelfoundry.testing import SpirvHazard, audit_spirv_bytes

        # Missing terminator & undefined target label %16 (truncated.spv pattern).
        truncated = _spv_words(
            (14, 2, 2),
            (15, 6, 10, 0x006B6E72),
            (16, 10, 31),
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),
            (176, 4, 14, 11, 12),
            (250, 14, 15, 16),
            (248, 15),
            (61, 1, 20, 11),
            (62, 12, 20),
            (56,),  # OpFunctionEnd with no OpReturn / OpBranch and no %16
        )
        res_trunc = audit_spirv_bytes(truncated)
        assert res_trunc.verdict == "FAIL"
        assert res_trunc.error == "bad_entry_cfg"

        # Decoy entry %9 gets ContractionOff while real kernel %10 lacks it (other-first.spv pattern).
        decoy = _spv_words(
            (14, 2, 2),
            (15, 6, 9, 0x00796364),  # decoy entry %9
            (15, 6, 10, 0x006B6E72),  # real kernel %10
            (16, 9, 31),  # ContractionOff on %9 ONLY
            (43, 1, 5, 0x3F800000),
            (54, 1, 10, 0, 2),
            (55, 3, 11),
            (55, 3, 12),
            (248, 13),
            (176, 4, 14, 11, 12),
            (250, 14, 15, 16),
            (248, 15),
            (61, 1, 20, 11),
            (133, 1, 21, 20, 5),
            (129, 1, 22, 21, 5),
            (62, 12, 22),
            (249, 16),
            (248, 16),
            (253,),
            (56,),
            (54, 1, 9, 0, 2),
            (248, 25),
            (253,),
            (56,),
        )
        res_decoy = audit_spirv_bytes(decoy)
        assert res_decoy.verdict == "FAIL"
        assert res_decoy.hazard_mask & int(SpirvHazard.NO_CONTRACTION_OFF)
        assert res_decoy.hazard_mask & int(SpirvHazard.NO_GLOBAL_STORE)

    def test_valid_vulkan_glcompute_shader_passes(self):
        from kernelfoundry.testing import audit_spirv_bytes

        # Mirrors tasks/templates/vulkan_vector_add/vector_add_kernel.comp (Logical GLSL450 GLCompute).
        vk = _spv_words(
            (14, 0, 1),  # OpMemoryModel Logical GLSL450
            (15, 5, 10, 0x6E69616D, 0),  # OpEntryPoint GLCompute %10 "main"
            (71, 4, 11, 28),  # OpDecorate %4 BuiltIn GlobalInvocationId
            (43, 1, 3, 0),  # uint 0
            (59, 2, 4, 1),  # %4 = GlobalInvocationId (Input)
            (59, 2, 5, 12),  # %5 = ABuf (StorageBuffer)
            (59, 2, 6, 12),  # %6 = BBuf (StorageBuffer)
            (59, 2, 7, 12),  # %7 = OutBuf (StorageBuffer)
            (59, 2, 8, 9),  # %8 = PushConstant
            (54, 1, 10, 0, 2),  # main()
            (248, 11),
            (65, 2, 12, 4, 3),  # AccessChain gid.x
            (61, 1, 13, 12),  # i = Load gid.x (provenance 0)
            (65, 2, 14, 8, 3),  # AccessChain pc.n
            (61, 1, 15, 14),  # n = Load pc.n
            (174, 1, 16, 13, 15),  # OpUGreaterThanEqual i >= n
            (250, 16, 17, 18),  # BranchConditional
            (248, 17),
            (253,),  # early return
            (248, 18),
            (65, 2, 19, 5, 3, 13),  # &a[i]
            (61, 1, 20, 19),  # a[i]
            (65, 2, 21, 6, 3, 13),  # &b[i]
            (61, 1, 22, 21),  # b[i]
            (129, 1, 23, 20, 22),  # a[i] + b[i]
            (65, 2, 24, 7, 3, 13),  # &c[i]
            (62, 24, 23),  # c[i] = a[i] + b[i]
            (253,),
            (56,),
        )
        res = audit_spirv_bytes(vk)
        assert res.passed is True
        assert res.env == "vulkan"
        assert res.hazard_mask == 0
        assert res.stores == 1
        assert res.branches == 1

    def test_external_verifier_null_sha256_parses_cleanly(self, tmp_path):
        from kernelfoundry.testing import audit_spirv_file

        spv = tmp_path / "oversize.spv"
        spv.write_bytes(b"\x00" * 16)
        wrapper = tmp_path / "null_sha_verifier.sh"
        wrapper.write_text(
            "#!/bin/sh\n"
            'printf \'{"verdict":"FAIL","sha256":null,"env":"unknown","words":0,'
            '"float_ops":0,"xmx_ops":0,"stores":0,"branches":0,"mutable_ops":0,'
            '"hazard_mask":0,"error":"size_limit"}\\n\'\n'
            "exit 1\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        res = audit_spirv_file(spv, verifier_cmd=str(wrapper))
        assert res.verdict == "FAIL"
        assert res.sha256 == ""
        assert res.error == "size_limit"
