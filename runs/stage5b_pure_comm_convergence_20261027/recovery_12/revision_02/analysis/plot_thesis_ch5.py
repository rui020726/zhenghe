"""Thesis chapter 5 figures, built from artefacts already on disk.

Figure 5.2 ``fig5_comm_g_scaling`` -- cross-scale extrapolation, one row of three panels:
  (a) absolute on-time rate (%), (b) channel uses per world (fan-out included),
  (c) broadcast-timeout waste.  Each panel carries a single continuous G axis
  24, 30, 36, 42, 48, 54, 60, 72 | 84, 96, 108; the line is broken at the regime
  change and a dotted rule marks it, so stage 1 (target-scale extension, five
  (N, N_sub) combinations, 25 episodes per level) and stage 2 (joint extrapolation,
  N_sub = 6, 27 episodes per level) share one axis and one y range.
  Six methods: Flooding, RED-AQM, Token-Bucket, AHP-Utility, LinUCB-Bandit, Ours.

Figure 5.3 ``fig5_comm_delivery_sweep`` -- packet delivery probability sweep, aggregated
  over the three configurations (24 episodes per level), which is the caliber chapter 5
  quotes: (a) on-time ratio vs Flooding, (b) broadcast-timeout waste.  p = 0.7 rows come
  from the frozen archives and their waste is re-measured from those worlds' logs.

Also writes the complete curve points behind both figures:

    execution/classic/THESIS_FIG_DATA.json
    execution/classic/THESIS_TABLE_5_4_scale.md
    execution/classic/THESIS_TABLE_5_5_delivery.md

    D:/project_env/python.exe analysis/plot_thesis_ch5.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "analysis"))

from comm_efficiency import measure  # noqa: E402
from plot_classic_scale import STYLE  # noqa: E402
from plot_paper_ours import configure, require_fonts  # noqa: E402

OUT = BASE / "execution/figures"
CLASSIC = BASE / "execution/classic"
CELL_TAG = re.compile(r"(G\d+R\d+N\d+)(?:S(\d+))?")

SCALE_ARMS = ("normal_immediate", "red_aqm", "token_bucket", "ahp_utility",
              "linucb_bandit", "v4f@200")
SCALE_LABEL = {"normal_immediate": "Flooding（全量广播）", "red_aqm": "RED-AQM",
               "token_bucket": "Token-Bucket", "ahp_utility": "AHP-Utility",
               "linucb_bandit": "LinUCB-Bandit", "v4f@200": "本文方法 (Ours)"}
STAGE1 = (24, 30, 36, 42, 48, 54, 60, 72)
STAGE2 = (84, 96, 108)
SWITCH = 78.0

DELIVERY_CELLS = ((24, 6, 6), (48, 6, 6), (48, 12, 6))
DELIVERY_P = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DELIVERY_ARMS = ("normal_immediate", "dedup_immediate", "event_maxwait",
                 "slack_matched_rate", "v4f@200")
DELIVERY_DIR = {"normal_immediate": "normal_immediate", "dedup_immediate": "dedup_immediate",
                "event_maxwait": "event_maxwait", "slack_matched_rate": "slack_matched_rate",
                "v4f@200": "v4f_200"}
#: (root, prefix or None).  ``None`` means a dedicated root that holds one arm only.
DELIVERY_ARCHIVE = {"normal_immediate": ("execution/baselines/grid_v2",
                                         ("normal_immediate",)),
                    "dedup_immediate": ("execution/baselines/grid_v2",
                                        ("dedup_immediate",)),
                    "event_maxwait": ("execution/baselines/paper_traditional_v1",
                                      ("event_maxwait",)),
                    "slack_matched_rate": ("execution/baselines/paper_slack_matched", None),
                    "v4f@200": ("execution/train_v4f_anchor/eval_200_s8", None)}
DELIVERY_LABEL = {"normal_immediate": "Flooding（全量广播）",
                  "dedup_immediate": "Dedup-Flooding（仅去重）",
                  "event_maxwait": "ET-MaxWait（事件+超时）",
                  "slack_matched_rate": "EDF-Matched（同量级时限）",
                  "v4f@200": "本文方法 (Ours)"}
DELIVERY_STYLE = {"normal_immediate": STYLE["normal_immediate"],
                  "dedup_immediate": dict(color="#7F7F7F", ls=":", marker="s", mfc="white",
                                          lw=1.1, ms=4.2, mew=1.0, zorder=3),
                  "event_maxwait": dict(color="#B8860B", ls="-.", marker="P", mfc="white",
                                        lw=1.1, ms=4.6, mew=1.0, zorder=3),
                  "slack_matched_rate": dict(color="#8E44AD", ls=":", marker="v", mfc="white",
                                             lw=1.3, ms=4.5, mew=1.0, zorder=4),
                  "v4f@200": STYLE["v4f@200"]}


def load(path):
    return json.loads((BASE / path).read_text(encoding="utf-8"))


def light_axis(axis):
    """Chapter-4 style: no top/right frame, faint dashed grid, inward ticks."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#444444")
    axis.spines["bottom"].set_color("#444444")
    axis.spines["left"].set_linewidth(0.7)
    axis.spines["bottom"].set_linewidth(0.7)
    axis.grid(True, color="#DADADA", linewidth=0.4, linestyle="--")
    axis.set_axisbelow(True)
    axis.tick_params(direction="in", top=False, right=False, length=2.8, width=0.7)


def pad_limits(axis, values, low_fraction=0.12, high_fraction=0.24, floor=0.0):
    finite = np.asarray([v for v in values if np.isfinite(v)])
    if not finite.size:
        return
    low, high = float(finite.min()), float(finite.max())
    span = max(high - low, 1e-3)
    axis.set_ylim(max(floor, low - low_fraction * span), high + high_fraction * span)


def waste_from_logs(root, prefixes, want):
    """Waste counts over the leaves of one archive root that ``want`` accepts."""
    distinct = waste = 0
    logs = BASE / root / "world_logs"
    if not logs.is_dir():
        return 0, 0
    for directory in sorted(logs.iterdir()):
        if not directory.is_dir() or directory.name.startswith("_"):
            continue
        parts = directory.name.split("__")
        if len(parts) != 4:
            continue
        if prefixes and not any(parts[1].startswith(prefix + "_") for prefix in prefixes):
            continue
        match = CELL_TAG.search(parts[1])
        if match is None:
            continue
        numbers = [int(value) for value in re.findall(r"\d+", match.group(1))]
        if not want(tuple(numbers), int(parts[3])):
            continue
        inner = [path for path in directory.iterdir() if path.is_dir()]
        if len(inner) != 1:
            continue
        reading = measure(inner[0])
        distinct += reading["distinct_broadcast"]
        waste += reading["waste_n"]
    return distinct, waste


# ------------------------------------------------------------------ figure 5.2
def scale_table():
    table = load("execution/classic/SCALE_RESULTS.json")["table"]
    out = {"stage1": {}, "stage2": {}}
    for stage, grid, goals in (("stage1", "g_sweep", STAGE1), ("stage2", "deep", STAGE2)):
        for goal in goals:
            row = table[grid].get(str(goal)) or table[grid].get(goal) or {}
            out[stage][goal] = {arm: {"q": row[arm]["q"], "cu": row[arm]["cu"],
                                      "waste": row[arm]["waste"]}
                               for arm in SCALE_ARMS if arm in row}
    return out


def fig_scaling(data):
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.9))
    panels = (("q", "绝对按时完成率（%）", 100.0),
              ("cu", "场均通信次数（含扇出）", 1.0),
              ("waste", "播报超时未完成率", 1.0))
    letters = "abc"
    handles = []
    for index, (key, ylabel, scale) in enumerate(panels):
        axis = axes[index]
        drawn = []
        for arm in SCALE_ARMS:
            for stage, goals in (("stage1", STAGE1), ("stage2", STAGE2)):
                values = []
                for goal in goals:
                    record = data[stage].get(goal, {}).get(arm)
                    value = None if record is None else record[key]
                    values.append(np.nan if value is None else value * scale)
                drawn.extend(values)
                line, = axis.plot(goals, values, **STYLE[arm])
                if stage == "stage1" and index == 0:
                    handles.append(line)
        pad_limits(axis, drawn)
        axis.set_xticks(list(STAGE1) + list(STAGE2))
        axis.set_xticklabels([str(goal) for goal in STAGE1] + [str(goal) for goal in STAGE2],
                             rotation=90, fontsize=7.2)
        axis.set_xlim(21, 111)
        axis.set_xlabel("任务数 G")
        axis.set_ylabel(ylabel)
        axis.axvline(SWITCH, color="#8A8A8A", lw=0.8, ls=":", zorder=1)
        axis.text(0.0, 1.02, "(%s)" % letters[index], transform=axis.transAxes,
                  ha="left", va="bottom", fontsize=8.5)
        light_axis(axis)
        low, high = axis.get_ylim()
        axis.text(48, high - 0.05 * (high - low), "阶段一", ha="center", va="top",
                  fontsize=6.8, color="#4A4A4A")
        axis.text(96, high - 0.05 * (high - low), "阶段二", ha="center", va="top",
                  fontsize=6.8, color="#4A4A4A")
    figure.legend(handles=handles, labels=[SCALE_LABEL[arm] for arm in SCALE_ARMS],
                  loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.13),
                  frameon=False, fontsize=7.4, handlelength=1.8, columnspacing=1.2)
    figure.text(0.5, 0.955,
                "阶段一：目标规模扩展，5 组 (N, N_sub)，25 回合/档    "
                "｜    阶段二：联合规模外推，N_sub=6，27 回合/档",
                ha="center", va="top", fontsize=7.0, color="#333333")
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in (".png", ".pdf"):
        figure.savefig(OUT / ("fig5_comm_g_scaling" + suffix))
    plt.close(figure)
    print("wrote fig5_comm_g_scaling")


# ------------------------------------------------------------------ figure 5.3
def delivery_rows(arm):
    """Per-p rows for one arm; p=0.7 is read from the frozen archive."""
    rows = {}
    path = BASE / "execution/extended/delivery" / DELIVERY_DIR[arm] / "RESULTS.json"
    if path.exists():
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]:
            if row.get("status") != "ok":
                continue
            rows.setdefault(float(row["delivery_probability"]), []).append(row)
    root, prefixes = DELIVERY_ARCHIVE[arm]
    archive = BASE / root / ("BASELINES.json" if root.startswith("execution/baselines")
                             else "EVAL.json")
    archived = []
    for row in json.loads(archive.read_text(encoding="utf-8"))["results"]:
        if row.get("status") != "ok":
            continue
        if "arm" in row and row["arm"] != arm:
            continue
        if tuple(row["cell"]) in DELIVERY_CELLS:
            archived.append(row)
    if archived:
        waste_by_cell = {}
        for cell in DELIVERY_CELLS:
            waste_by_cell[cell] = waste_from_logs(
                root, prefixes,
                lambda c, scene, cell=cell: c == cell and 2301901 <= scene <= 2301908)
        rows[0.7] = (archived, waste_by_cell)
    return rows


def delivery_table():
    out = {}
    for arm in DELIVERY_ARMS:
        rows = delivery_rows(arm)
        for probability in DELIVERY_P:
            entry = rows.get(probability)
            if not entry:
                continue
            waste_by_cell = None
            if isinstance(entry, tuple):
                entry, waste_by_cell = entry
            for cell in DELIVERY_CELLS:
                own = [row for row in entry if tuple(row["cell"]) == cell]
                if not own:
                    continue
                on_time = sum(int(row["on_time"]) for row in own)
                goals = sum(int(row["generated_goals"]) for row in own)
                uses = sum(int(row["emissions"]) * int(row["cell"][2]) for row in own)
                if waste_by_cell is None:
                    distinct = sum(int(row.get("waste_waste_d") or 0) for row in own)
                    waste = sum(int(row.get("waste_waste_n") or 0) for row in own)
                else:
                    distinct, waste = waste_by_cell[cell]
                out.setdefault(str(probability), {}).setdefault(
                    "%d_%d_%d" % cell, {})[arm] = {
                        "on_time": on_time, "goals": goals,
                        "q": on_time / goals if goals else None,
                        "cu": uses / len(own),
                        "waste_d": distinct, "waste_n": waste,
                        "waste": (waste / distinct) if distinct else None,
                        "waste_source": "sweep" if waste_by_cell is None else "archive",
                        "worlds": len(own)}
    return out


def pooled(delivery):
    """The caliber chapter 5 quotes: the three configurations pooled, 24 episodes per level."""
    out = {}
    for probability in DELIVERY_P:
        entry = delivery.get(str(probability), {})
        base_on_time = sum(entry.get("%d_%d_%d" % cell, {})
                           .get("normal_immediate", {}).get("on_time", 0)
                           for cell in DELIVERY_CELLS)
        out[str(probability)] = {}
        for arm in DELIVERY_ARMS:
            rows = [entry.get("%d_%d_%d" % cell, {}).get(arm) for cell in DELIVERY_CELLS]
            rows = [row for row in rows if row]
            if not rows or not base_on_time:
                continue
            on_time = sum(row["on_time"] for row in rows)
            goals = sum(row["goals"] for row in rows)
            distinct = sum(row["waste_d"] for row in rows)
            waste = sum(row["waste_n"] for row in rows)
            per_config = []
            for cell in DELIVERY_CELLS:
                record = entry.get("%d_%d_%d" % cell, {}).get(arm)
                reference = entry.get("%d_%d_%d" % cell, {}).get("normal_immediate")
                if record and reference and reference["on_time"]:
                    per_config.append(record["on_time"] / reference["on_time"])
            out[str(probability)][arm] = {
                "on_time": on_time, "goals": goals,
                "q": on_time / goals if goals else None,
                "ratio": on_time / base_on_time,
                "ratio_min": min(per_config) if per_config else None,
                "ratio_max": max(per_config) if per_config else None,
                "waste": (waste / distinct) if distinct else None,
                "waste_d": distinct, "waste_n": waste,
                "cu": (sum(row["cu"] * row["worlds"] for row in rows)
                       / sum(row["worlds"] for row in rows)),
                "worlds": sum(row["worlds"] for row in rows)}
    return out


def fig_delivery(data):
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    handles = []
    for index, (key, ylabel) in enumerate(
            (("ratio", "相对 Flooding 按时完成比"), ("waste", "播报超时未完成率"))):
        axis = axes[index]
        drawn = []
        for arm in DELIVERY_ARMS:
            values, lows, highs = [], [], []
            for probability in DELIVERY_P:
                record = data.get(str(probability), {}).get(arm)
                if record is None or record.get(key) is None:
                    values.append(np.nan)
                    lows.append(np.nan)
                    highs.append(np.nan)
                    continue
                values.append(record[key])
                if key == "ratio":
                    lows.append(record["ratio_min"] if record["ratio_min"] is not None
                                else record[key])
                    highs.append(record["ratio_max"] if record["ratio_max"] is not None
                                 else record[key])
                else:
                    lows.append(record[key])
                    highs.append(record[key])
            drawn.extend(values)
            line, = axis.plot(DELIVERY_P, values, **DELIVERY_STYLE[arm])
            if index == 0:
                handles.append(line)
        pad_limits(axis, drawn)
        axis.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        axis.set_xlim(0.27, 1.03)
        # Mixed Chinese + mathtext loses the Chinese glyphs in this renderer, so the
        # symbol stays plain here; the LaTeX caption may write $p_{\mathrm{del}}$.
        axis.set_xlabel("信道单包投递成功概率 p_del")
        axis.set_ylabel(ylabel)
        axis.axvline(0.7, color="#8A8A8A", lw=0.8, ls=":", zorder=1)
        if key == "ratio":
            axis.axhline(0.95, color="#B03A2E", lw=0.8, ls="--", zorder=1)
            low, high = axis.get_ylim()
            axis.text(1.01, 0.95, "y=0.95", fontsize=6.8, color="#B03A2E", va="center",
                      ha="right")
            axis.text(0.71, low + 0.03 * (high - low), "p_del=0.7（训练默认）",
                      fontsize=6.8, color="#4A4A4A", va="bottom")
        axis.text(0.0, 1.02, "(%s)" % "ab"[index], transform=axis.transAxes,
                  ha="left", va="bottom", fontsize=8.5)
        light_axis(axis)
    figure.legend(handles=handles, labels=[DELIVERY_LABEL[arm] for arm in DELIVERY_ARMS],
                  loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10),
                  frameon=False, fontsize=7.4, handlelength=1.8, columnspacing=1.2)
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in (".png", ".pdf"):
        figure.savefig(OUT / ("fig5_comm_delivery_sweep" + suffix))
    plt.close(figure)
    print("wrote fig5_comm_delivery_sweep")


# ------------------------------------------------------------------ tables
def write_tables(scale, delivery, aggregate):
    lines = ["# 表 5.4 完整曲线点（两阶段跨规模外推）", "",
             "阶段一：G 扫描（5 组 (N, N_sub)，25 回合/档）；阶段二：深档 G×R×S（N_sub=6，27 回合/档）。",
             "每个档位给出 绝对按时完成率(%) / 场均通信次数(含扇出) / 播报超时未完成率。", ""]
    for stage, goals in (("stage1", STAGE1), ("stage2", STAGE2)):
        lines.append("## %s" % ("阶段一 G=24–72" if stage == "stage1" else "阶段二 G=84–108"))
        lines.append("")
        lines.append("| 方法 | " + " | ".join("G=%d" % goal for goal in goals) + " |")
        lines.append("|---" * (len(goals) + 1) + "|")
        for arm in SCALE_ARMS:
            cells = []
            for goal in goals:
                record = scale[stage].get(goal, {}).get(arm)
                cells.append("—" if record is None or record["q"] is None
                             else "%.1f / %.1f / %.3f" % (record["q"] * 100.0, record["cu"],
                                                          record["waste"]))
            lines.append("| %s | %s |" % (SCALE_LABEL[arm], " | ".join(cells)))
        lines.append("")
    (CLASSIC / "THESIS_TABLE_5_4_scale.md").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8", newline="\n")

    lines = ["# 表 5.5 单包投递概率扫描（3 配置聚合，24 回合/档）", "",
             "每格：相对 Flooding 按时完成比 / 绝对按时率(%) / 播报超时未完成率 / 场均通信次数。",
             "聚合口径 = 三配置 (24,6,6)(48,6,6)(48,12,6) 合并，与正文 0.952–1.030 / 0.084–0.172 一致；",
             "p=0.7 为冻结基线：行取自归档评估，浪费率按该配置自己的世界日志重新测量。", ""]
    lines.append("## 三配置聚合（正文口径）")
    lines.append("")
    lines.append("| 方法 | " + " | ".join("p=%.1f" % p for p in DELIVERY_P) + " |")
    lines.append("|---" * (len(DELIVERY_P) + 1) + "|")
    for arm in DELIVERY_ARMS:
        cells = []
        for probability in DELIVERY_P:
            record = aggregate.get(str(probability), {}).get(arm)
            if record is None or record["ratio"] is None:
                cells.append("—")
                continue
            cells.append("%.3f / %.1f / %.3f / %.1f"
                         % (record["ratio"], record["q"] * 100.0,
                            record["waste"] or float("nan"), record["cu"]))
        lines.append("| %s | %s |" % (DELIVERY_LABEL[arm], " | ".join(cells)))
    lines.append("")
    for cell in DELIVERY_CELLS:
        key = "%d_%d_%d" % cell
        lines.append("## 分配置 (%d,%d,%d)" % cell)
        lines.append("")
        lines.append("| 方法 | " + " | ".join("p=%.1f" % p for p in DELIVERY_P) + " |")
        lines.append("|---" * (len(DELIVERY_P) + 1) + "|")
        for arm in DELIVERY_ARMS:
            cells = []
            for probability in DELIVERY_P:
                entry = delivery.get(str(probability), {}).get(key, {})
                record = entry.get(arm)
                base = entry.get("normal_immediate")
                if record is None or base is None:
                    cells.append("—")
                    continue
                cells.append("%.3f / %.1f / %.3f / %.1f"
                             % (record["on_time"] / base["on_time"] if base["on_time"]
                                else float("nan"), record["q"] * 100.0,
                                record["waste"] or float("nan"), record["cu"]))
            lines.append("| %s | %s |" % (DELIVERY_LABEL[arm], " | ".join(cells)))
        lines.append("")
    (CLASSIC / "THESIS_TABLE_5_5_delivery.md").write_text("\n".join(lines) + "\n",
                                                         encoding="utf-8", newline="\n")


def main():
    require_fonts()
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    scale = scale_table()
    delivery = delivery_table()
    aggregate = pooled(delivery)
    fig_scaling(scale)
    fig_delivery(aggregate)
    write_tables(scale, delivery, aggregate)
    payload = {"schema": "stage5b-thesis-ch5-figures/2", "scale": scale,
               "delivery_per_config": delivery, "delivery_pooled": aggregate}
    (CLASSIC / "THESIS_FIG_DATA.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print("wrote execution/classic/THESIS_FIG_DATA.json")
    ours = aggregate.get("0.7", {}).get("v4f@200")
    if ours:
        ratios = [aggregate[str(p)]["v4f@200"]["ratio"] for p in DELIVERY_P
                  if "v4f@200" in aggregate.get(str(p), {})]
        wastes = [aggregate[str(p)]["v4f@200"]["waste"] for p in DELIVERY_P
                  if "v4f@200" in aggregate.get(str(p), {})]
        print("Ours pooled ratio %.3f–%.3f, waste %.3f–%.3f"
              % (min(ratios), max(ratios), min(wastes), max(wastes)))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
