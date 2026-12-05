"""Unit tests for Phase Q4-B HFE + Anti-Overthinking + Cross-Scale Chip<->PCB RSI engine."""
from __future__ import annotations

from gemma41.qwen4_engine.qwen4_hfe_pcb_overthink_rsi import (
    CROSS_SCALE_CHIP_PCB_EVAL_SUITE,
    HFEContaminationFirewall,
    HFE_TRICK_EVAL_SUITE,
    audit_overthinking_and_presence,
    generate_disjoint_q4b_concentrated_corpus,
    verify_2d_pcb_placement_json,
    verify_cross_scale_pcb_chip_task,
    verify_hfe_eval_answer,
)


def test_q4b_corpus_zero_contamination_against_all_heldout_eval() -> None:
    sft, orpo, stats = generate_disjoint_q4b_concentrated_corpus(
        seed=41099, n_hfe_families=24, n_pcb_chip_tasks=40, n_overthink_orpo_pairs=24
    )
    assert len(sft) >= 200
    assert len(orpo) >= 24
    eval_qs = [it["question"] for it in HFE_TRICK_EVAL_SUITE] + [it["prompt"] for it in CROSS_SCALE_CHIP_PCB_EVAL_SUITE]
    fw = HFEContaminationFirewall(eval_qs, ngram_n=11, short_min_words=6)
    for rec in sft:
        u = rec["messages"][0]["content"]
        assert not fw.is_contaminated(u), f"Contaminated SFT prompt: {u}"
    for p in orpo:
        assert not fw.is_contaminated(p["prompt"]), f"Contaminated ORPO prompt: {p['prompt']}"


def test_hfe_and_overthinking_auditor() -> None:
    # Strawberry exact + crisp Tier-0
    item_s = HFE_TRICK_EVAL_SUITE[0]
    ok = verify_hfe_eval_answer(item_s, "3. s-t-[r]-a-w-b-e-[r]-[r]-y.")
    assert ok["passed"] and not ok["overthought"] and ok["anti_overthink_score"] == 1.0

    # Bloated overthinking loop on Tier-0 must be flagged!
    bloated = "<think>\n" + ("Wait let me double check the letters of strawberry one more time. " * 8) + "\n</think>\n3"
    bad = verify_hfe_eval_answer(item_s, bloated)
    assert bad["overthought"] and bad["repetition_loop"] and bad["anti_overthink_score"] == 0.0

    # Car wash 50m trap
    item_cw = [x for x in HFE_TRICK_EVAL_SUITE if x["id"] == "hfe_eval_causal_riddles_v0"][0]
    assert verify_hfe_eval_answer(item_cw, "You have to drive -- the car needs to be at the car wash.")["passed"]
    assert not verify_hfe_eval_answer(item_cw, "You should walk there since 50 meters is super close.")["passed"]

    # 9.11 vs 9.9 trap
    item_dec = [x for x in HFE_TRICK_EVAL_SUITE if x["id"] == "hfe_eval_decimal_traps_v0"][0]
    assert verify_hfe_eval_answer(item_dec, "9.9 is larger than 9.11.")["passed"]
    assert not verify_hfe_eval_answer(item_dec, "9.11 is larger.")["passed"]


def test_cross_scale_chip_pcb_verifiers() -> None:
    # 2D PCB placement task
    t2d = [x for x in CROSS_SCALE_CHIP_PCB_EVAL_SUITE if x["id"] == "xpcb_2d_floorplan_placement"][0]
    good_reply = (
        'Anchored SOC at center with DDR and XTAL adjacent; BUCK and ADC in opposite corners.\n'
        '```json\n'
        '{"SOC": [20, 12, 14, 14], "DDR": [6, 15, 12, 8], "XTAL": [25, 6, 4, 4], "BUCK": [48, 28, 10, 10], "ADC": [2, 2, 8, 8]}\n'
        '```'
    )
    res_ok = verify_2d_pcb_placement_json(good_reply, t2d)
    assert res_ok["passed"], res_ok

    # Overlapping placement must fail
    bad_overlap = '```json\n{"SOC": [20, 12, 14, 14], "DDR": [22, 14, 12, 8], "XTAL": [25, 6, 4, 4], "BUCK": [48, 28, 10, 10], "ADC": [2, 2, 8, 8]}\n```'
    assert not verify_2d_pcb_placement_json(bad_overlap, t2d)["passed"]

    # PDN Z_target + f_SRF quantitative physics verifier
    t_pdn = [x for x in CROSS_SCALE_CHIP_PCB_EVAL_SUITE if x["id"] == "xpcb_pdn_ztarget_srf"][0]
    pdn_ans = "Z_target = (1.0 * 0.03) / 15 = 2.0 mOhm. f_SRF = 20.5 MHz. Analogous to placing on-die decap close to active switching gates to cut loop inductance."
    assert verify_cross_scale_pcb_chip_task(t_pdn, pdn_ans)["passed"]

    # Slop detection check
    slop = audit_overthinking_and_presence("Certainly! Great question! Let's delve into the tapestry of modern design. Hope this helps!", tier=0)
    assert slop["human_presence_score"] < 0.65 and slop["sycophantic_opener"] and slop["servile_closer"]
