"""SiliconBench-EDA v1.1: 4-Tier Execution-Verified Chip Design, Multi-PDK Layout & Exponential PPA Benchmark."""
from gemma41.siliconbench_eda.harness import (
    SILICONBENCH_EDA_CANARY,
    SiliconBenchSuite,
    run_yosys_synthesis_audit,
)
from gemma41.siliconbench_eda.ppa_scoring import (
    PPAStandardReference,
    STAGE_PROGRESSION_GATES,
    evaluate_stage_progression,
    exponential_axis_score,
    format_two_attempt_scorecard,
    run_yosys_post_synth_metrics,
    score_ppa_exponential,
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
    "PPAStandardReference",
    "STAGE_PROGRESSION_GATES",
    "evaluate_stage_progression",
    "exponential_axis_score",
    "score_ppa_exponential",
    "run_yosys_post_synth_metrics",
    "format_two_attempt_scorecard",
    "compile_and_run_sv_project",
    "run_mutation_testing_suite",
    "run_yosys_synthesis_audit",
]
