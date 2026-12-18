"""Thesis chapter 5 figures, built from artefacts already on disk.

Figure 5.2 ``fig5_comm_g_scaling`` -- two-stage cross-scale extrapolation.
  Stage 1: G = 24..72, the five (R, N) pairs, 25 episodes per level (G sweep).
  Stage 2: G = 84..108, N = 6 fixed, 27 episodes per level (deep G x R x S grid).
  Rows: absolute on-time rate (%), channel uses per world (emissions x subscribers),
  broadcast-timeout waste.  Six methods: Flooding, RED-AQM, Token-Bucket, AHP-Utility,
  LinUCB-Bandit, Ours.

Figure 5.3 ``fig5_comm_delivery_sweep`` -- per-packet delivery probability sweep.
  Configs (24,6,6), (48,6,6), (48,12,6) x 8 scenes (24 episodes per level) x
  p_del in {0.3..1.0}.  p = 0.7 is the frozen baseline, so its rows come from the
  archived runs and its waste is re-measured from those worlds' logs.
  Columns: on-time ratio vs Flooding, absolute on-time (%), waste, channel uses per world.

Also writes the complete curve points behind both figures (the thesis table 5.4 only
recorded seven levels and no waste):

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
SCALE_LABEL = {"normal_immediate": "Flooding (全量广播)", "red_aqm": "RED-AQM",
               "token_bucket": "Token-Bucket", "ahp_utility": "AHP-Utility",
               "linucb_bandit": "LinUCB-Bandit", "v4f@200": "本文方法 (Ours)"}
STAGE1 = (24, 30, 36, 42, 48, 54, 60, 72)
STAGE2 = (84, 96, 108)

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
DELIVERY_LABEL = {"normal_immediate": "Flooding (全量广播)", "dedup_immediate": "Dedup (仅去重)",
                  "event_maxwait": "ET-MaxWait (事件+超时)", "slack_matched_rate": "EDF-Matched (同字节时限)",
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
    figure, axes = plt.subplots(3, 2, figsize=(7.16, 6.4))
    metrics = (("q", "绝对按时完成率（%）", 100.0),
               ("cu", "场均通信次数（含扇出）", 1.0),
               ("waste", "播报超时未完成率", 1.0))
    handles = []
    for column, (stage, goals, title) in enumerate(
            (("stage1", STAGE1, "阶段一：目标规模扩展 G=24–72（5 组 (R,N)，25 回合/档）"),
             ("stage2", STAGE2, "阶段二：联合规模外推 G=84–108（N=6，27 回合/档）"))):
        for row, (key, ylabel, scale) in enumerate(metrics):
            axis = axes[row][column]
            drawn = []
            for arm in SCALE_ARMS:
                values = []
                for goal in goals:
                    record = data[stage].get(goal, {}).get(arm)
                    value = None if record is None else record[key]
                    values.append(np.nan if value is None else value * scale)
                drawn.extend(values)
                line, = axis.plot(goals, values, label=SCALE_LABEL[arm], **STYLE[arm])
                if row == 0 and column == 0:
                    handles.append(line)
            finite = np.asarray([v for v in drawn if np.isfinite(v)])
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
                span = max(high - low, 1e-3)
                axis.set_ylim(max(0.0, low - 0.12 * span), high + 0.22 * span)
            axis.set_xticks(list(goals))
            axis.set_xlim(min(goals) - 2, max(goals) + 2)
            if row == 2:
                axis.set_xlabel("任务数 G")
            axis.set_ylabel(ylabel)
            if row == 0:
                axis.set_title(title, fontsize=8.4)
    figure.legend(handles=handles, labels=[SCALE_LABEL[arm] for arm in SCALE_ARMS],
                  loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03),
                  frameon=True, fontsize=8.2)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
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
            waste_pair = None
            if isinstance(entry, tuple):
                entry, waste_pair = entry
            for cell in DELIVERY_CELLS:
                own = [row for row in entry if tuple(row["cell"]) == cell]
                if not own:
                    continue
                on_time = sum(int(row["on_time"]) for row in own)
                goals = sum(int(row["generated_goals"]) for row in own)
                uses = sum(int(row["emissions"]) * int(row["cell"][2]) for row in own)
                if waste_pair is None:
                    distinct = sum(int(row.get("waste_waste_d") or 0) for row in own)
                    waste = sum(int(row.get("waste_waste_n") or 0) for row in own)
                else:
                    distinct, waste = waste_pair[cell]
                out.setdefault(str(probability), {}).setdefault(
                    "%d_%d_%d" % cell, {})[arm] = {
                        "on_time": on_time, "goals": goals,
                        "q": on_time / goals if goals else None,
                        "cu": uses / len(own),
                        "waste": (waste / distinct) if distinct else None,
                        "waste_source": "sweep" if waste_pair is None else "archive",
                        "worlds": len(own)}
    return out


def fig_delivery(data):
    figure, axes = plt.subplots(len(DELIVERY_CELLS), 4, figsize=(7.16, 6.2))
    columns = ("ratio", "q", "waste", "cu")
    titles = ("相对 Flooding 按时比", "绝对按时完成率（%）", "播报超时未完成率", "场均通信次数（含扇出）")
    handles = []
    for row, cell in enumerate(DELIVERY_CELLS):
        label = "G%d R%d N%d" % cell
        for column, key in enumerate(columns):
            axis = axes[row][column]
            drawn = []
            for arm in DELIVERY_ARMS:
                values = []
                for probability in DELIVERY_P:
                    entry = data.get(str(probability), {}).get("%d_%d_%d" % cell, {})
                    record = entry.get(arm)
                    if record is None:
                        values.append(np.nan)
                        continue
                    if key == "ratio":
                        base = entry.get("normal_immediate")
                        values.append(np.nan if not base or not base["on_time"]
                                      else record["on_time"] / base["on_time"])
                    elif key == "q":
                        values.append(record["q"] * 100.0)
                    else:
                        values.append(record[key])
                drawn.extend(values)
                line, = axis.plot(DELIVERY_P, values, label=DELIVERY_LABEL[arm],
                                  **DELIVERY_STYLE[arm])
                if row == 0 and column == 0:
                    handles.append(line)
            axis.set_xticks([0.3, 0.5, 0.7, 1.0])
            axis.set_xlim(0.26, 1.04)
            if row == len(DELIVERY_CELLS) - 1:
                axis.set_xlabel("单包投递成功概率 p")
            if column == 0:
                axis.set_ylabel("%s\n%s" % (label, titles[column]))
            else:
                axis.set_ylabel(titles[column])
            finite = np.asarray([v for v in drawn if np.isfinite(v)])
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
                span = max(high - low, 1e-3)
                axis.set_ylim(max(0.0, low - 0.12 * span), high + 0.22 * span)
    figure.legend(handles=handles, labels=[DELIVERY_LABEL[arm] for arm in DELIVERY_ARMS],
                  loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03),
                  frameon=True, fontsize=8.2)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    for suffix in (".png", ".pdf"):
        figure.savefig(OUT / ("fig5_comm_delivery_sweep" + suffix))
    plt.close(figure)
    print("wrote fig5_comm_delivery_sweep")


# ------------------------------------------------------------------ tables
def write_tables(scale, delivery):
    lines = ["# 表 5.4 完整曲线点（两阶段跨规模外推）", "",
             "阶段一：G 扫描（5 组 (R,N)，25 回合/档）；阶段二：深档 G×R×S（N=6，27 回合/档）。",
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

    lines = ["# 表 5.5 单包投递概率扫描（3 配置 × 8 场景 × 8 档 p）", "",
             "每格：相对 Flooding 按时比 / 绝对按时率(%) / 播报超时未完成率 / 场均通信次数。",
             "p=0.7 为冻结基线：行取自归档评估，浪费率按该配置自己的世界日志重新测量。", ""]
    for cell in DELIVERY_CELLS:
        key = "%d_%d_%d" % cell
        lines.append("## G%d R%d N%d" % cell)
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
                             % (record["on_time"] / base["on_time"] if base["on_time"] else float("nan"),
                                record["q"] * 100.0, record["waste"] or float("nan"),
                                record["cu"]))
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
    fig_scaling(scale)
    fig_delivery(delivery)
    write_tables(scale, delivery)
    payload = {"schema": "stage5b-thesis-ch5-figures/1", "scale": scale,
               "delivery": delivery}
    (CLASSIC / "THESIS_FIG_DATA.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print("wrote execution/classic/THESIS_FIG_DATA.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
