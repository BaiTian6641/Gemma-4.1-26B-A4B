"""SiliconBench-Omni v2.0: 6-Stage Execution-Verified Chip Design, Multimodal+MCP Custom Layout & 7-Axis Agent Benchmark."""
from gemma41.siliconbench_eda.custom_layout_engine import (
    FOUNDRY_LAYOUT_DRM,
    render_block_pnr_4panel_png,
    render_custom_layout_png,
    run_custom_layout_drc_lvs_pex,
    write_gdsii_file,
)
from gemma41.siliconbench_eda.harness import (
    SILICONBENCH_EDA_CANARY,
    SiliconBenchSuite,
    run_yosys_synthesis_audit,
)
from gemma41.siliconbench_eda.omni_eval_7axis import (
    OMNI_6_STAGE_GATES,
    OMNI_7_AXES,
    compute_omni_7axis_radar,
    evaluate_omni_6stage_progression,
    verify_signoff_report_integrity,
    verify_write_as_you_go_ledger,
)
from gemma41.siliconbench_eda.omni_mcp_server import MCP_TOOL_SCHEMAS, OmniEDAMCPServer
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
    "OMNI_6_STAGE_GATES",
    "OMNI_7_AXES",
    "FOUNDRY_LAYOUT_DRM",
    "MCP_TOOL_SCHEMAS",
    "OmniEDAMCPServer",
    "evaluate_stage_progression",
    "evaluate_omni_6stage_progression",
    "compute_omni_7axis_radar",
    "verify_write_as_you_go_ledger",
    "verify_signoff_report_integrity",
    "run_custom_layout_drc_lvs_pex",
    "write_gdsii_file",
    "render_custom_layout_png",
    "render_block_pnr_4panel_png",
    "exponential_axis_score",
    "score_ppa_exponential",
    "run_yosys_post_synth_metrics",
    "format_two_attempt_scorecard",
    "compile_and_run_sv_project",
    "run_mutation_testing_suite",
    "run_yosys_synthesis_audit",
]
