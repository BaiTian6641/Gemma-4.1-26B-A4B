"""SiliconBench-EDA v1.0: 3-Tier Execution-Verified Chip Design & EDA Agent Benchmark."""
from gemma41.siliconbench_eda.harness import (
    SILICONBENCH_EDA_CANARY,
    SiliconBenchSuite,
    run_yosys_synthesis_audit,
)
from gemma41.siliconbench_eda.verilator_engine import (
    MutationReport,
    SiliconBenchWorkspace,
    SimRunResult,
    compile_and_run_sv_project,
    run_mutation_testing_suite,
)

__all__ = [
    "SILICONBENCH_EDA_CANARY",
    "SiliconBenchSuite",
    "SiliconBenchWorkspace",
    "SimRunResult",
    "MutationReport",
    "compile_and_run_sv_project",
    "run_mutation_testing_suite",
    "run_yosys_synthesis_audit",
]
