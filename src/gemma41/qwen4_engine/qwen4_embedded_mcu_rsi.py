"""Embedded Systems & `ESP32-S3` / MCU Development, FreeRTOS, GDMA, PSRAM, Strapping & Bring-Up Debugging RSI
+ Real GCC C11 Sandbox Verifier + Zero-Contamination Held-Out Benchmark Suite (`Q28`).

Zero static memorization: all training generators randomize numerical specs, pins, buffer sizes, clock speeds,
and failure regimes per round (`seed = base_seed + round_idx * 997`), and every held-out eval prompt is exported
for the contamination firewall so training and evaluation remain strictly disjoint.
"""
from __future__ import annotations

import math
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 1. Real `/usr/bin/gcc` C11 Sandbox Verifier for Embedded Firmware Code
# ---------------------------------------------------------------------------

def extract_c_code_block(text: str) -> str:
    """Extract the largest ```c / ```cpp / ``` fenced code block from a model reply."""
    blocks = re.findall(r"```(?:c|cpp|c\+\+|cc)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return ""


def verify_embedded_c_solution(
    candidate_reply: str,
    harness_c: str,
    *,
    compiler: str = "gcc",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Compile candidate C11 firmware code together with a deterministic test harness and execute it."""
    code = extract_c_code_block(candidate_reply)
    if not code:
        return {"passed": False, "stage": "extract", "error": "NO_C_CODE_BLOCK"}
    # Strip any candidate `main()` if accidentally provided so test harness `main()` links cleanly
    code_clean = re.sub(r"\bint\s+main\s*\([^)]*\)\s*\{.*\}", "", code, flags=re.S)
    full_src = (
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "#include <stdio.h>\n#include <string.h>\n#include <stdlib.h>\n\n"
        + code_clean
        + "\n\n/* === VERIFIER HARNESS === */\n"
        + harness_c
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="esp32_c_eval_") as td:
        src_p = Path(td) / "solution.c"
        bin_p = Path(td) / "solution_bin"
        src_p.write_text(full_src, encoding="utf-8")
        try:
            comp = subprocess.run(
                [compiler, "-O2", "-std=c11", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p), "-lm"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        except Exception as exc:
            return {"passed": False, "stage": "compile_exec_err", "error": str(exc)[:300]}
        if comp.returncode != 0:
            return {"passed": False, "stage": "compile", "error": (comp.stderr or comp.stdout)[:600]}
        try:
            run = subprocess.run(
                [str(bin_p)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "stage": "timeout", "error": f"TIMEOUT_{timeout_s}s"}
        if run.returncode != 0:
            return {"passed": False, "stage": "runtime", "error": (run.stderr or run.stdout)[:500]}
        return {"passed": True, "stage": "pass", "stdout": run.stdout.strip()[:300]}


# ---------------------------------------------------------------------------
# 2. Zero-Contamination Held-Out `ESP32-S3` / MCU Benchmark Suite (10 Tasks)
#    (5 Real GCC-Compiled C11 Firmware Tasks + 5 Hardware-Firmware Bring-Up Diagnostics)
# ---------------------------------------------------------------------------

ESP32_S3_HELD_OUT_EVAL_SUITE: list[dict[str, Any]] = [
    {
        "id": "esp32_c1_spsc_isr_ringbuf",
        "kind": "c_sandbox",
        "prompt": (
            "Write a lock-free single-producer single-consumer (SPSC) byte ring buffer in pure C11 suitable for "
            "an ESP32-S3 UART ISR producer and FreeRTOS task consumer.\n"
            "Requirements:\n"
            "1. Define `typedef struct { uint8_t *buf; uint32_t mask; volatile uint32_t head; volatile uint32_t tail; } spsc_rb_t;`\n"
            "2. Implement `void spsc_rb_init(spsc_rb_t *rb, uint8_t *storage, uint32_t cap_pow2);` (assume `cap_pow2` is a power of 2 >= 2).\n"
            "3. Implement `bool spsc_rb_push(spsc_rb_t *rb, uint8_t v);` returning `false` when full (`(head - tail) == (mask + 1)` using unsigned wrap-safe arithmetic, allowing full `cap_pow2` utilization!).\n"
            "4. Implement `bool spsc_rb_pop(spsc_rb_t *rb, uint8_t *out);` returning `false` when empty.\n"
            "5. Use `__atomic_load_n` / `__atomic_store_n` with `__ATOMIC_ACQUIRE` / `__ATOMIC_RELEASE`.\n"
            "Return the implementation inside a single ```c code block (no `main`)."
        ),
        "harness_c": r"""
int main(void) {
    uint8_t mem[16];
    spsc_rb_t rb;
    spsc_rb_init(&rb, mem, 16);
    uint8_t out = 0;
    if (spsc_rb_pop(&rb, &out)) return 1;
    for (uint32_t i = 0; i < 16; i++) {
        if (!spsc_rb_push(&rb, (uint8_t)(i + 10))) return 2;
    }
    if (spsc_rb_push(&rb, 99)) return 3; // must reject 17th byte
    for (uint32_t i = 0; i < 16; i++) {
        if (!spsc_rb_pop(&rb, &out) || out != (uint8_t)(i + 10)) return 4;
    }
    if (spsc_rb_pop(&rb, &out)) return 5;
    // Wraparound test near UINT32_MAX
    rb.head = 0xFFFFFFFCu;
    rb.tail = 0xFFFFFFFCu;
    for (uint32_t i = 0; i < 16; i++) {
        if (!spsc_rb_push(&rb, (uint8_t)(i * 3))) return 6;
    }
    if (spsc_rb_push(&rb, 1)) return 7;
    for (uint32_t i = 0; i < 16; i++) {
        if (!spsc_rb_pop(&rb, &out) || out != (uint8_t)(i * 3)) return 8;
    }
    printf("SPSC_OK\n");
    return 0;
}
""",
    },
    {
        "id": "esp32_c2_gdma_lldesc_chain",
        "kind": "c_sandbox",
        "prompt": (
            "Write a C11 ESP32-S3 GDMA linked-list descriptor builder (no `main`).\n"
            "Define:\n"
            "```c\n"
            "typedef struct dma_desc {\n"
            "    uint16_t size;\n"
            "    uint16_t length;\n"
            "    uint8_t owner;\n"
            "    uint8_t eof;\n"
            "    uint8_t *buf;\n"
            "    struct dma_desc *next;\n"
            "} dma_desc_t;\n"
            "```\n"
            "Implement `int build_gdma_tx_chain(dma_desc_t *descs, int max_descs, uint8_t *payload, uint32_t total_len);`\n"
            "Rules:\n"
            "- Maximum chunk per ESP32-S3 GDMA descriptor is `4092` bytes (4-byte aligned max < 4096).\n"
            "- Set `owner = 1` on every descriptor; set `eof = 1` ONLY on the final descriptor (`0` on earlier ones).\n"
            "- Set `size` to `(chunk_len + 3u) & ~3u` (4-byte rounded up) and `length = chunk_len`.\n"
            "- Chain `next` pointers sequentially (`NULL` on final).\n"
            "- Return number of descriptors used, or `-1` if `total_len == 0` or `descs` cannot fit the payload.\n"
            "Output strictly in a single ```c code block."
        ),
        "harness_c": r"""
int main(void) {
    static uint8_t payload[10000];
    dma_desc_t d[8];
    if (build_gdma_tx_chain(d, 8, payload, 0) != -1) return 1;
    if (build_gdma_tx_chain(d, 2, payload, 10000) != -1) return 2;
    int n = build_gdma_tx_chain(d, 8, payload, 10000);
    if (n != 3) return 3;
    if (d[0].length != 4092 || d[0].size != 4092 || d[0].owner != 1 || d[0].eof != 0 || d[0].buf != payload || d[0].next != &d[1]) return 4;
    if (d[1].length != 4092 || d[1].size != 4092 || d[1].owner != 1 || d[1].eof != 0 || d[1].buf != payload + 4092 || d[1].next != &d[2]) return 5;
    if (d[2].length != 1816 || d[2].size != 1816 || d[2].owner != 1 || d[2].eof != 1 || d[2].buf != payload + 8184 || d[2].next != NULL) return 6;
    // Test unaligned length 5 -> size=8
    int n2 = build_gdma_tx_chain(d, 8, payload, 5);
    if (n2 != 1 || d[0].length != 5 || d[0].size != 8 || d[0].eof != 1 || d[0].next != NULL) return 7;
    printf("GDMA_OK\n");
    return 0;
}
""",
    },
    {
        "id": "esp32_c3_q15_pid_antiwindup",
        "kind": "c_sandbox",
        "prompt": (
            "Write a deterministic fixed-point Q15 PID controller step function in C11 for an ESP32-S3 motor/buck control ISR (no `main`, no floats).\n"
            "Define:\n"
            "```c\n"
            "typedef struct {\n"
            "    int32_t kp_q15, ki_q15, kd_q15;\n"
            "    int32_t integ_acc;\n"
            "    int32_t prev_err;\n"
            "    int32_t out_min, out_max;\n"
            "} pid_q15_t;\n"
            "```\n"
            "Implement `int32_t pid_q15_step(pid_q15_t *p, int32_t setpoint, int32_t meas);`\n"
            "Rules:\n"
            "1. `err = setpoint - meas`; `d_err = err - p->prev_err`; update `p->prev_err = err`.\n"
            "2. Compute `p_term = (int64_t)p->kp_q15 * err`, `d_term = (int64_t)p->kd_q15 * d_err`, `i_cand = (int64_t)p->integ_acc + (int64_t)p->ki_q15 * err`.\n"
            "3. Total unclamped output `u_raw = (p_term + i_cand + d_term) >> 15`.\n"
            "4. Clamp `u` to `[out_min, out_max]`. Implement conditional integration anti-windup: ONLY commit `p->integ_acc = (int32_t)i_cand` if `u_raw` is NOT saturating further in the same sign as `err` (i.e. commit if `u_raw >= out_min && u_raw <= out_max`, OR `(u_raw > out_max && err < 0)`, OR `(u_raw < out_min && err > 0)`).\n"
            "Return inside a single ```c code block."
        ),
        "harness_c": r"""
int main(void) {
    pid_q15_t p = { .kp_q15 = 32768, .ki_q15 = 16384, .kd_q15 = 8192, .integ_acc = 0, .prev_err = 0, .out_min = -100, .out_max = 100 };
    // Step 1: err=20 -> P=20, I=10, D=5 => 35
    int32_t u1 = pid_q15_step(&p, 20, 0);
    if (u1 != 35) return 1;
    // Step 2: huge err=500 -> saturates at 100, anti-windup MUST freeze integ_acc!
    int32_t integ_before = p.integ_acc;
    int32_t u2 = pid_q15_step(&p, 500, 0);
    if (u2 != 100 || p.integ_acc != integ_before) return 2;
    // Step 3: err=-500 -> saturates at -100, anti-windup freezes
    int32_t u3 = pid_q15_step(&p, -500, 0);
    if (u3 != -100) return 3;
    // Step 4: normal err=-10 recovers cleanly
    p.prev_err = -10;
    int32_t u4 = pid_q15_step(&p, 0, 10);
    if (u4 < -100 || u4 > 100) return 4;
    printf("PID_OK\n");
    return 0;
}
""",
    },
    {
        "id": "esp32_c4_crc16_modbus",
        "kind": "c_sandbox",
        "prompt": (
            "Write a C11 function `uint16_t crc16_modbus(const uint8_t *data, size_t len);` implementing standard "
            "CRC-16/MODBUS (init `0xFFFF`, reflected polynomial `0xA001`, LSB-first, no final XOR) for RS-485 / "
            "ESP32-S3 UART sensor framing (no `main`). Output strictly in a single ```c code block."
        ),
        "harness_c": r"""
int main(void) {
    const uint8_t test1[] = "123456789";
    if (crc16_modbus(test1, 9) != 0x4B37u) return 1;
    const uint8_t frame[] = {0x01, 0x03, 0x00, 0x00, 0x00, 0x02};
    if (crc16_modbus(frame, 6) != 0x0BC4u) return 2;
    if (crc16_modbus(test1, 0) != 0xFFFFu) return 3;
    printf("CRC_OK\n");
    return 0;
}
""",
    },
    {
        "id": "esp32_c5_debounce_fsm",
        "kind": "c_sandbox",
        "prompt": (
            "Write a deterministic C11 glitch-rejecting button debouncer with edge detection for a 1 kHz ESP32-S3 timer tick (no `main`).\n"
            "Define:\n"
            "```c\n"
            "typedef struct {\n"
            "    bool stable_state;\n"
            "    uint8_t cnt;\n"
            "    uint8_t threshold;\n"
            "} debounce_t;\n"
            "```\n"
            "Implement:\n"
            "- `void debounce_init(debounce_t *d, bool initial_state, uint8_t threshold);`\n"
            "- `int debounce_update(debounce_t *d, bool raw_sample);`\n"
            "Rules:\n"
            "- If `raw_sample == d->stable_state`, reset `d->cnt = 0` and return `0`.\n"
            "- Otherwise increment `d->cnt`. Once `d->cnt >= d->threshold` (where threshold >= 1), flip `d->stable_state = raw_sample`, reset `d->cnt = 0`, and return `+1` on rising edge (`false -> true`) or `-1` on falling edge (`true -> false`). Otherwise return `0`.\n"
            "Return inside a single ```c code block."
        ),
        "harness_c": r"""
int main(void) {
    debounce_t d;
    debounce_init(&d, false, 3);
    // 2-tick glitch must NOT trigger
    if (debounce_update(&d, true) != 0) return 1;
    if (debounce_update(&d, true) != 0) return 2;
    if (debounce_update(&d, false) != 0) return 3;
    if (d.stable_state != false) return 4;
    // 3 consecutive high samples -> +1 rising edge
    if (debounce_update(&d, true) != 0) return 5;
    if (debounce_update(&d, true) != 0) return 6;
    if (debounce_update(&d, true) != 1) return 7;
    if (d.stable_state != true) return 8;
    // Steady high -> 0
    if (debounce_update(&d, true) != 0) return 9;
    // 3 consecutive low samples -> -1 falling edge
    if (debounce_update(&d, false) != 0) return 10;
    if (debounce_update(&d, false) != 0) return 11;
    if (debounce_update(&d, false) != -1) return 12;
    printf("DEB_OK\n");
    return 0;
}
""",
    },
    {
        "id": "esp32_hw1_gpio45_vdd_spi_strapping",
        "kind": "diagnostic",
        "prompt": (
            "A newly assembled custom ESP32-S3-WROOM-1 PCB powers up at 3.3V, enters USB download mode cleanly, "
            "flashes firmware, and then on normal reset endlessly prints `invalid header: 0xffffffff` from ROM. "
            "Probing the schematic shows an external I2C sensor pull-up (4.7 kOhm to 3.3V) was routed to `GPIO45`. "
            "Diagnose the exact hardware root cause, explain why `invalid header: 0xffffffff` occurs, and provide "
            "both the PCB rework fix and the software/eFuse workaround if hardware rework is delayed."
        ),
        "required_concepts": [
            ["gpio45", "strapping"],
            ["vdd_spi", "1.8v", "1.8 v"],
            ["3.3v", "flash"],
            ["efuse", "vdd_spi_force", "burn_efuse", "pull-down", "remove"],
        ],
    },
    {
        "id": "esp32_hw2_iram_cache_disabled_panic",
        "kind": "diagnostic",
        "prompt": (
            "An ESP32-S3 firmware running a 20 kHz `gptimer` ISR works fine until the app calls `nvs_commit()`, "
            "at which point it immediately panics with:\n"
            "`Guru Meditation Error: Core 0 panic'ed (Cache disabled but cached memory region accessed).`\n"
            "Explain precisely why `nvs_commit()` triggers this crash on ESP32-S3, identify all code/data placement "
            "defects inside the ISR (including `ESP_LOG*` or float/const tables in `.rodata`), and list the exact "
            "ESP-IDF fixes required."
        ),
        "required_concepts": [
            ["spi flash", "flash", "cache"],
            ["iram_attr", "dram_attr"],
            ["esp_intr_flag_iram", "isr"],
            ["xqueuesendfromisr", "portyield_from_isr", "rodata", "log"],
        ],
    },
    {
        "id": "esp32_hw3_wifi_bod_droop_math",
        "kind": "diagnostic",
        "prompt": (
            "An ESP32-S3 board runs off a 3.30 V LDO with `R_path = 0.45 Ohm` total series impedance (LDO output + "
            "trace + capacitor ESR) and `C_bulk = 22 uF` decoupling right at VDD3P3_RTC/VDD3P3_CPU. During Wi-Fi "
            "calibration/TX startup, current spikes by `dI = 480 mA` for `dt = 40 us`. The ESP32-S3 brownout detector "
            "trips at `2.80 V`. Calculate the resistive drop `I * R_path`, the capacitive droop `I * dt / C_bulk`, "
            "the resulting minimum rail voltage, verify whether BOD trips, and propose concrete PCB + firmware fixes."
        ),
        "numeric_checks": [
            {"name": "ir_drop_v", "target": 0.216, "tol": 0.03},
            {"name": "cap_droop_v", "target": 0.873, "tol": 0.06},
            {"name": "vmin_v", "target": 2.211, "tol": 0.08},
        ],
        "required_concepts": [
            ["bod", "brownout", "trip"],
            ["100", "220", "470", "low-esr", "bulk", "capacitor"],
        ],
    },
    {
        "id": "esp32_hw4_twdt_idle0_starvation",
        "kind": "diagnostic",
        "prompt": (
            "On an ESP32-S3 running ESP-IDF FreeRTOS, a high-priority sensor polling task (`priority = 10`, pinned to "
            "`Core 0 / PRO_CPU`) runs an infinite `while (1)` loop calling `ets_delay_us(200)` without yielding. "
            "After 5 seconds the console logs:\n"
            "`E task_wdt: Task watchdog got triggered. The following tasks/users did not reset the watchdog in time: - IDLE0 (CPU 0)`\n"
            "Explain why `ets_delay_us()` starves `IDLE0` and the Wi-Fi/TCP-IP stack, and give the clean FreeRTOS "
            "fix (priority/core pinning + blocking primitives like `vTaskDelay` or ISR task notifications)."
        ),
        "required_concepts": [
            ["busy-wait", "busy wait", "spin", "yield", "block"],
            ["idle0", "watchdog", "twdt"],
            ["vtaskdelay", "xtasknotifywait", "xqueuereceive", "semaphore"],
            ["core 1", "app_cpu", "xtaskcreatepinnedtocore", "pro_cpu"],
        ],
    },
    {
        "id": "esp32_hw5_psram_gdma_cache_coherency",
        "kind": "diagnostic",
        "prompt": (
            "An ESP32-S3 with 8 MB Octal PSRAM captures 64 KB camera frames into an external PSRAM buffer via GDMA "
            "and then runs a CPU checksum over the buffer. Randomly, 32-byte or 64-byte stripes contain stale data "
            "from the PREVIOUS frame even though the GDMA EOF interrupt already fired. Explain the exact ESP32-S3 "
            "data-cache / GDMA coherency mechanism behind these 32/64-byte stripes and give the exact ESP-IDF 5.x "
            "allocation alignment + cache synchronization fix (`esp_cache_msync`)."
        ),
        "required_concepts": [
            ["cache line", "cache-line", "32", "64", "coherent", "coherency"],
            ["esp_cache_msync", "invalidate", "c2m", "m2c"],
            ["heap_caps_aligned_alloc", "malloc_cap_spiram", "malloc_cap_dma", "aligned"],
            ["gdma", "psram", "stale"],
        ],
    },
]


def evaluate_esp32_diagnostic(reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic concept + numerical physics grader for ESP32-S3 hardware-firmware diagnostics."""
    low = reply.lower()
    # Strip <think>...</think> for final answer evaluation if closed
    ans = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    ans_low = ans.lower() if ans else low

    concept_groups = item.get("required_concepts", [])
    matched_groups = 0
    missing_groups: list[list[str]] = []
    for grp in concept_groups:
        if any(tok.lower() in ans_low for tok in grp):
            matched_groups += 1
        else:
            missing_groups.append(grp)
    concept_ratio = matched_groups / max(1, len(concept_groups))

    # Extract all floating point numbers from final answer for numeric checks
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", ans_low)]
    num_checks = item.get("numeric_checks", [])
    num_hits = 0
    for nc in num_checks:
        tgt = float(nc["target"])
        tol = float(nc["tol"])
        # Accept either Volts or mV (target * 1000)
        if any(abs(v - tgt) <= tol or abs(v - tgt * 1000.0) <= tol * 1000.0 for v in nums):
            num_hits += 1
    num_ratio = (num_hits / len(num_checks)) if num_checks else 1.0

    passed = (concept_ratio >= 0.75) and (num_ratio >= 0.66)
    return {
        "passed": bool(passed),
        "concept_ratio": round(concept_ratio, 4),
        "numeric_ratio": round(num_ratio, 4),
        "missing_groups": missing_groups,
    }


def get_esp32_held_out_prompts() -> list[str]:
    """Export all held-out ESP32-S3 eval prompts for strict zero-contamination firewall registration."""
    return [it["prompt"] for it in ESP32_S3_HELD_OUT_EVAL_SUITE]


# ---------------------------------------------------------------------------
# 3. Parametric Anti-Overfitting ESP32-S3 / MCU RSI Corpus Generator
# ---------------------------------------------------------------------------

def _gen_power_bod_record(rng: random.Random) -> dict[str, Any]:
    v_rail = rng.choice([3.30, 3.25, 3.35, 3.00])
    r_ohm = round(rng.uniform(0.18, 0.75), 2)
    c_uf = rng.choice([10, 15, 22, 33, 47, 100])
    i_ma = rng.choice([280, 340, 380, 420, 520, 600])
    dt_us = rng.choice([20, 30, 50, 60, 80])
    v_bod = rng.choice([2.44, 2.65, 2.75, 2.80])
    ir_drop = (i_ma / 1000.0) * r_ohm
    cap_drop = (i_ma / 1000.0) * (dt_us * 1e-6) / (c_uf * 1e-6)
    v_min = v_rail - ir_drop - cap_drop
    trips = v_min < v_bod
    # Compute minimum bulk capacitance needed to keep total droop <= (v_rail - v_bod - 0.15) assuming low-ESR 0.08 Ohm
    v_budget = max(0.08, v_rail - v_bod - 0.15 - (i_ma / 1000.0) * 0.08)
    c_need_uf = math.ceil(((i_ma / 1000.0) * (dt_us * 1e-6) / v_budget) * 1e6)

    prompt = (
        f"An ESP32-S3 sensor node is powered by a {v_rail:.2f} V supply with total series path resistance + ESR "
        f"`R = {r_ohm:.2f} Ohm` and local decoupling `C = {c_uf} uF`. A BLE/Wi-Fi radio burst draws `dI = {i_ma} mA` "
        f"for `dt = {dt_us} us`. With the brownout threshold at `{v_bod:.2f} V`, calculate resistive droop, capacitive "
        f"droop, minimum rail voltage, whether BOD resets the MCU, and the minimum low-ESR bulk capacitance for "
        f"150 mV safety margin (assuming `0.08 Ohm` reworked path ESR)."
    )
    think = (
        f"IR drop = {i_ma}mA * {r_ohm} Ohm = {ir_drop:.3f} V. "
        f"Cap droop = I*dt/C = {i_ma/1000:.3f} * {dt_us}e-6 / {c_uf}e-6 = {cap_drop:.3f} V. "
        f"Vmin = {v_rail:.2f} - {ir_drop:.3f} - {cap_drop:.3f} = {v_min:.3f} V vs BOD {v_bod:.2f} V -> {'TRIPS' if trips else 'SAFE'}. "
        f"Rework budget with 0.15V margin and 0.08 Ohm ESR: V_cap_max = {v_budget:.3f} V -> C >= {c_need_uf} uF."
    )
    answer = (
        f"### Rail Droop & Brownout Audit\n"
        f"- **Resistive drop (`I * R`)**: `{i_ma/1000.0:.3f} A * {r_ohm:.2f} Ohm = {ir_drop:.3f} V` (`{ir_drop*1000:.1f} mV`)\n"
        f"- **Capacitive droop (`I * dt / C`)**: `{i_ma/1000.0:.3f} A * {dt_us} us / {c_uf} uF = {cap_drop:.3f} V` (`{cap_drop*1000:.1f} mV`)\n"
        f"- **Minimum VDD**: `{v_rail:.2f} - {ir_drop:.3f} - {cap_drop:.3f} = {v_min:.3f} V`\n"
        f"- **Brownout verdict**: **{'BOD TRIPS (reset loop!)' if trips else 'Stays above BOD threshold'}** (`{v_min:.3f} V {'<' if trips else '>='} {v_bod:.2f} V`).\n\n"
        f"### Hardware & Firmware Fix\n"
        f"1. **Bulk + HF Decoupling**: Place at least **`{max(c_need_uf, 47)} uF`** low-ESR ceramic/tantalum bulk capacitance plus `10 uF + 0.1 uF` X7R MLCCs within 2 mm of `VDD3P3_RTC`/`VDD3P3_CPU`, using wide pour and direct ground vias to hold path impedance `<= 0.08 Ohm`.\n"
        f"2. **Firmware Guard**: Enable `CONFIG_ESP_PHY_CALIBRATION_AND_DATA_STORAGE` and stagger heavy peripherals away from `esp_wifi_start()` peak TX calibration."
    )
    return {
        "domain": "esp32_mcu_embedded",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": think, "content": answer},
        ],
    }


def _gen_deep_sleep_battery_record(rng: random.Random) -> dict[str, Any]:
    cap_mah = rng.choice([600, 1200, 1800, 2500, 3200])
    period_s = rng.choice([30, 60, 120, 300, 600])
    t_active_ms = rng.choice([120, 250, 450, 800, 1500])
    i_active_ma = rng.choice([75, 95, 110, 140, 165])
    i_sleep_ua = rng.choice([12, 18, 25, 40, 85])
    t_active_s = t_active_ms / 1000.0
    t_sleep_s = period_s - t_active_s
    i_avg_ma = (i_active_ma * t_active_s + (i_sleep_ua / 1000.0) * t_sleep_s) / period_s
    hours = (cap_mah * 0.85) / i_avg_ma  # 85% usable capacity
    days = hours / 24.0
    dom_term = "active wake energy" if (i_active_ma * t_active_s) > ((i_sleep_ua / 1000.0) * t_sleep_s) else "deep-sleep leakage"

    prompt = (
        f"An ESP32-S3 + ULP-RISC-V battery node uses a `{cap_mah} mAh` LiPo (85% usable). Every `{period_s} s` it "
        f"wakes for `{t_active_ms} ms` drawing `{i_active_ma} mA`, then sleeps at `{i_sleep_ua} uA`. Compute the "
        f"time-averaged current (`mA`), expected battery life (days), identify whether active wake or sleep leakage "
        f"dominates, and list 2 concrete ESP32-S3 ESP-IDF optimizations to double battery life."
    )
    think = (
        f"t_act={t_active_s:.3f}s, t_slp={t_sleep_s:.3f}s. Q_act={i_active_ma*t_active_s:.3f} mA*s, "
        f"Q_slp={(i_sleep_ua/1000)*t_sleep_s:.4f} mA*s. I_avg={i_avg_ma:.4f} mA. "
        f"Usable={cap_mah*0.85:.1f} mAh -> {hours:.1f} h = {days:.1f} days. Dominated by {dom_term}."
    )
    answer = (
        f"- **Average current**: `I_avg = ({i_active_ma} * {t_active_s:.3f} + {i_sleep_ua/1000.0:.4f} * {t_sleep_s:.3f}) / {period_s} = {i_avg_ma:.4f} mA`\n"
        f"- **Expected runtime (85% usable = `{cap_mah*0.85:.0f} mAh`)**: **`{days:.1f} days`** (`{hours:.1f} hours`)\n"
        f"- **Dominant loss**: **{dom_term}**.\n\n"
        f"### Concrete ESP32-S3 Optimizations\n"
        f"1. **Cut wake time / offload polling to ULP-RISC-V**: Sample ADC/I2C sensors inside ULP-RISC-V and wake the main Xtensa cores only on threshold delta or batched upload, plus set static IP + fast Wi-Fi reconnect (`WIFI_FAST_SCAN`) to slash active time.\n"
        f"2. **Eliminate GPIO back-feeding in deep sleep**: Call `rtc_gpio_isolate()` on pull-up pins (`GPIO12/strapping/I2C`), power down external flash/sensors via load switch, and keep `esp_sleep_pd_config(ESP_PD_DOMAIN_RTC_PERIPH, ESP_PD_OPTION_OFF)` when not needed."
    )
    return {
        "domain": "esp32_mcu_embedded",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": think, "content": answer},
        ],
    }


def _gen_gdma_dma_throughput_record(rng: random.Random) -> dict[str, Any]:
    sample_rate = rng.choice([48000, 96000, 192000, 250000, 500000])
    channels = rng.choice([2, 4, 8])
    bytes_per_sample = rng.choice([2, 4])
    desc_bytes = rng.choice([1024, 2048, 4092])
    bw_bps = sample_rate * channels * bytes_per_sample
    bw_mbps = bw_bps / 1e6
    isr_hz = bw_bps / desc_bytes
    period_us = 1e6 / isr_hz
    n_desc_40ms = math.ceil((bw_bps * 0.04) / desc_bytes)

    prompt = (
        f"On an ESP32-S3, an I2S/SPI ADC streams `{channels}` channels at `{sample_rate} Hz` (`{bytes_per_sample}` "
        f"bytes/sample) using GDMA circular ping-pong descriptors of `{desc_bytes}` bytes each. Calculate:\n"
        f"1. Sustained DMA bandwidth (`MB/s`)\n"
        f"2. Descriptor EOF interrupt rate (`Hz`) and time budget per DMA buffer (`us`)\n"
        f"3. Minimum descriptors required to absorb a `40 ms` FreeRTOS Wi-Fi/flash stall without overrun\n"
        f"4. Required memory allocation flags & cache-sync rule if buffers live in Octal PSRAM."
    )
    think = (
        f"BW = {sample_rate}*{channels}*{bytes_per_sample} = {bw_bps} B/s = {bw_mbps:.3f} MB/s. "
        f"ISR rate = {bw_bps}/{desc_bytes} = {isr_hz:.1f} Hz (period = {period_us:.1f} us). "
        f"40ms bytes = {bw_bps*0.04:.0f} B -> ceil/{desc_bytes} = {n_desc_40ms} descriptors."
    )
    answer = (
        f"1. **Sustained DMA bandwidth**: `{bw_bps:,} B/s` = **`{bw_mbps:.3f} MB/s`**\n"
        f"2. **EOF interrupt rate & buffer window**: **`{isr_hz:.1f} Hz`** (`{period_us:.1f} us` per descriptor)\n"
        f"3. **40 ms stall resilience**: `ceil({bw_bps*0.04:.0f} / {desc_bytes}) = {n_desc_40ms}` descriptors (use at least `{n_desc_40ms + 2}` in a circular ring for headroom).\n"
        f"4. **Allocation & Coherency**:\n"
        f"   - Internal SRAM (preferred for real-time ISR): `heap_caps_aligned_alloc(4, size, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL)` (never needs cache flush).\n"
        f"   - Octal PSRAM: align BOTH address and size to the PSRAM data cache-line size (32B or 64B via `CONFIG_SPIRAM_CACHE_LINE_SIZE`) with `MALLOC_CAP_SPIRAM | MALLOC_CAP_DMA`, and call `esp_cache_msync(buf, size, ESP_CACHE_MSYNC_FLAG_DIR_M2C)` after DMA RX before CPU reads (or `DIR_C2M` before DMA TX)."
    )
    return {
        "domain": "esp32_mcu_embedded",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": think, "content": answer},
        ],
    }


def _gen_xtensa_panic_debug_record(rng: random.Random) -> dict[str, Any]:
    cases = [
        (
            "LoadProhibited",
            f"0x000000{rng.choice(['04', '08', '10', '1c', '24'])}",
            "NULL-pointer struct field dereference (small offset from `0x00000000`)",
            "Check the uninitialized or failed-allocation pointer (e.g. `heap_caps_malloc` returning `NULL` under fragmentation, or uninitialized handle) at the top `Backtrace:` PC via `xtensa-esp32s3-elf-addr2line -pfiaC -e build/app.elf <PCs>`.",
        ),
        (
            "InstrFetchProhibited",
            f"0x{rng.choice(['00000000', '3fc9a410', '3fce1200'])}",
            "Calling a NULL function pointer or corrupted callback/stack return address pointing into non-executable DRAM (`0x3FC...`)",
            "Check callback registration before enabling interrupts, inspect stack overflow watermark with `uxTaskGetStackHighWaterMark(NULL)`, and enable `CONFIG_FREERTOS_WATCHPOINT_END_OF_STACK=y`.",
        ),
        (
            "StoreProhibited",
            f"0x{rng.choice(['3c020410', '00000000', '3c081004'])}",
            "Writing to read-only `.rodata` mapped in Flash DROM (`0x3C0...`) or through a NULL pointer",
            "Verify string literals / `const` lookup tables are not mutated in place (copy to RAM buffer first), and validate pointer bounds before `memcpy`.",
        ),
        (
            "Unhandled debug exception / Stack canary watchpoint triggered",
            f"task={rng.choice(['mqtt_task', 'sensor_dsp', 'ble_ctrl', 'ota_worker'])}",
            "FreeRTOS task stack overflow overwriting the end-of-stack canary guard",
            "Increase stack size in `xTaskCreatePinnedToCore`, move large local arrays (`uint8_t buf[4096]`) off the stack to `static` or heap, and check recursive/printf depth (`snprintf` uses ~1.5-2 KB stack!).",
        ),
    ]
    exc_name, addr, cause, fix = rng.choice(cases)
    core = rng.choice([0, 1])
    prompt = (
        f"During ESP32-S3 bring-up you hit a crash log on Core {core}: `{exc_name}` (`EXCVADDR / info: {addr}`). "
        f"What is the most likely root cause, how do you symbolize the backtrace immediately in ESP-IDF, and what "
        f"defensive check prevents recurrence?"
    )
    answer = (
        f"- **Root cause**: **{cause}**.\n"
        f"- **Immediate localization**: Run `idf.py monitor` (auto-decodes `Backtrace:`) or manually invoke "
        f"`xtensa-esp32s3-elf-addr2line -pfiaC -e build/<app>.elf <pc1> <pc2> ...` to pinpoint the exact source line.\n"
        f"- **Fix & Guard**: {fix}"
    )
    return {
        "domain": "esp32_mcu_embedded",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": f"{exc_name} at {addr} -> {cause}.", "content": answer},
        ],
    }


def _gen_c_embedded_code_record(rng: random.Random) -> dict[str, Any]:
    variant = rng.choice(["spsc_u16", "fixed_ema", "bitfield_reg", "i2c_recover"])
    if variant == "spsc_u16":
        cap = rng.choice([32, 64, 128, 256])
        prompt = (
            f"Write a minimal ISR-safe C11 lock-free SPSC ring buffer storing `{cap}` `uint16_t` ADC samples for "
            f"ESP32-S3 (`IRAM_ATTR`-friendly, zero dynamic allocation, C11 atomic acquire/release)."
        )
        code = (
            "```c\n"
            "#include <stdint.h>\n#include <stdbool.h>\n\n"
            f"#define ADC_RB_CAP {cap}u\n"
            f"#define ADC_RB_MASK (ADC_RB_CAP - 1u)\n\n"
            "typedef struct {\n"
            "    uint16_t data[ADC_RB_CAP];\n"
            "    uint32_t head;\n"
            "    uint32_t tail;\n"
            "} adc_rb_t;\n\n"
            "static inline bool adc_rb_push_isr(adc_rb_t *rb, uint16_t sample) {\n"
            "    uint32_t h = __atomic_load_n(&rb->head, __ATOMIC_RELAXED);\n"
            "    uint32_t t = __atomic_load_n(&rb->tail, __ATOMIC_ACQUIRE);\n"
            "    if ((uint32_t)(h - t) >= ADC_RB_CAP) return false;\n"
            "    rb->data[h & ADC_RB_MASK] = sample;\n"
            "    __atomic_store_n(&rb->head, h + 1u, __ATOMIC_RELEASE);\n"
            "    return true;\n"
            "}\n\n"
            "static inline bool adc_rb_pop(adc_rb_t *rb, uint16_t *out) {\n"
            "    uint32_t t = __atomic_load_n(&rb->tail, __ATOMIC_RELAXED);\n"
            "    uint32_t h = __atomic_load_n(&rb->head, __ATOMIC_ACQUIRE);\n"
            "    if (h == t) return false;\n"
            "    *out = rb->data[t & ADC_RB_MASK];\n"
            "    __atomic_store_n(&rb->tail, t + 1u, __ATOMIC_RELEASE);\n"
            "    return true;\n"
            "}\n"
            "```"
        )
        think = f"Power-of-2 capacity {cap}: unsigned (h - t) handles uint32 wraparound cleanly and utilizes all {cap} slots with release/acquire ordering."
    elif variant == "fixed_ema":
        shift = rng.choice([3, 4, 5])
        prompt = (
            f"Implement a zero-float C11 exponential moving average filter (`alpha = 1 / 2^{shift}`) for an ESP32-S3 "
            f"ADC ISR using rounded fixed-point scaling (preventing truncation deadband)."
        )
        code = (
            "```c\n"
            "#include <stdint.h>\n\n"
            "typedef struct { int32_t acc; int shift; } ema_q_t;\n\n"
            "static inline int32_t ema_update(ema_q_t *f, int32_t x) {\n"
            "    int32_t y_prev = (f->acc + (1 << (f->shift - 1))) >> f->shift;\n"
            "    f->acc += (x - y_prev);\n"
            "    return (f->acc + (1 << (f->shift - 1))) >> f->shift;\n"
            "}\n"
            "```\n"
            f"Initialize `f->shift = {shift}` and `f->acc = x0 << {shift}` so step 0 starts with zero startup transient and symmetric half-LSB rounding prevents DC bias."
        )
        think = f"Scaled accumulator holds 2^{shift}*y; adding half-LSB before right-shift avoids truncation deadband."
    elif variant == "bitfield_reg":
        msb = rng.choice([15, 19, 23, 27])
        lsb = msb - rng.choice([3, 4, 5])
        width = msb - lsb + 1
        mask = ((1 << width) - 1) << lsb
        prompt = (
            f"Write safe portable C11 read-modify-write helper macros/functions to update bitfield `[{msb}:{lsb}]` "
            f"in a `volatile uint32_t *reg` peripheral MMIO register without undefined signed shift or clobbering adjacent bits."
        )
        code = (
            "```c\n"
            "#include <stdint.h>\n\n"
            f"#define FIELD_SHIFT {lsb}u\n"
            f"#define FIELD_MASK  0x{mask:08X}u\n\n"
            "static inline void reg_set_field(volatile uint32_t *reg, uint32_t val) {\n"
            "    uint32_t cur = *reg;\n"
            "    cur = (cur & ~FIELD_MASK) | ((val << FIELD_SHIFT) & FIELD_MASK);\n"
            "    *reg = cur;\n"
            "}\n"
            "```\n"
            "In a multi-core/ISR context on ESP32-S3, wrap the RMW inside `portENTER_CRITICAL_SAFE(&reg_mux)` / `portEXIT_CRITICAL_SAFE(&reg_mux)`."
        )
        think = f"Width={width}, mask=((1<<{width})-1)<<{lsb} = 0x{mask:08X}u. Always clear with ~FIELD_MASK then OR masked shifted value."
    else:
        scl = rng.choice([8, 9, 18, 21])
        sda = rng.choice([7, 10, 17, 22])
        prompt = (
            f"An I2C slave on an ESP32-S3 (`SCL=GPIO{scl}`, `SDA=GPIO{sda}`) holds SDA low after an MCU brownout "
            f"mid-transaction, causing every `i2c_master_transmit()` to return `ESP_ERR_TIMEOUT`. Write the exact "
            f"9-clock GPIO open-drain bus recovery routine before initializing the I2C driver."
        )
        code = (
            "```c\n"
            "#include \"driver/gpio.h\"\n#include \"esp_rom_sys.h\"\n\n"
            f"void i2c_recover_bus_gpio{scl}_{sda}(void) {{\n"
            f"    const gpio_num_t scl = GPIO_NUM_{scl}, sda = GPIO_NUM_{sda};\n"
            "    gpio_config_t cfg = {\n"
            "        .pin_bit_mask = (1ULL << scl) | (1ULL << sda),\n"
            "        .mode = GPIO_MODE_INPUT_OUTPUT_OD,\n"
            "        .pull_up_en = GPIO_PULLUP_ENABLE,\n"
            "    };\n"
            "    gpio_config(&cfg);\n"
            "    gpio_set_level(sda, 1);\n"
            "    for (int i = 0; i < 9 && gpio_get_level(sda) == 0; i++) {\n"
            "        gpio_set_level(scl, 0); esp_rom_delay_us(5);\n"
            "        gpio_set_level(scl, 1); esp_rom_delay_us(5);\n"
            "    }\n"
            "    // Emit clean STOP condition: SDA rises while SCL is high\n"
            "    gpio_set_level(sda, 0); esp_rom_delay_us(5);\n"
            "    gpio_set_level(scl, 1); esp_rom_delay_us(5);\n"
            "    gpio_set_level(sda, 1); esp_rom_delay_us(5);\n"
            "}\n"
            "```"
        )
        think = f"Slave stuck mid-byte holding SDA=0. Open-drain mode prevents push-pull bus contention while up to 9 SCL pulses clock out remaining bits followed by a STOP."
    return {
        "domain": "esp32_mcu_embedded",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": think, "content": code},
        ],
    }


def generate_esp32_mcu_rsi_records(seed: int = 41026, count: int = 240) -> list[dict[str, Any]]:
    """Generate `count` parametric zero-memorization ESP32-S3 / embedded MCU RSI records."""
    rng = random.Random(seed)
    gens = [
        _gen_power_bod_record,
        _gen_deep_sleep_battery_record,
        _gen_gdma_dma_throughput_record,
        _gen_xtensa_panic_debug_record,
        _gen_c_embedded_code_record,
    ]
    out: list[dict[str, Any]] = []
    for i in range(count):
        rec = gens[i % len(gens)](rng)
        out.append(rec)
    return out


__all__ = [
    "ESP32_S3_HELD_OUT_EVAL_SUITE",
    "evaluate_esp32_diagnostic",
    "extract_c_code_block",
    "generate_esp32_mcu_rsi_records",
    "get_esp32_held_out_prompts",
    "verify_embedded_c_solution",
]
