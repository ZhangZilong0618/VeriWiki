#!/usr/bin/env python3
"""Build M1 Blind Expert Evaluation Excel Workbook + Private Answer Key."""
from __future__ import annotations

import json
import os
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(os.environ.get("VERIWIKI_ROOT", Path(__file__).resolve().parents[2]))
SAMPLE_JSON = ROOT / "data" / "m1_blind_eval_sample_160.json"
OUT_XLSX = ROOT / "M1_Expert_Blind_Evaluation.xlsx"
OUT_KEY = ROOT / "data" / "M1_BLIND_KEY_DO_NOT_SHARE.json"

FONT_MAIN = "PingFang SC"
C_NAVY = "1E3A5F"
C_SLATE = "334155"
C_LIGHT = "F1F5F9"
C_INPUT = "FEFCE8"
C_BORDER = "CBD5E1"

thin = Side(style="thin", color=C_BORDER)
med_navy = Side(style="medium", color=C_NAVY)
BORDER_CELL = Border(left=thin, right=thin, top=thin, bottom=thin)
BORDER_HDR = Border(left=thin, right=thin, top=med_navy, bottom=med_navy)


def build_rubric_sheet(ws):
    ws.title = "评分说明"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "VeriWiki 知识单元学科专家盲评指南（《材料力学性能》留出教材，n = 160）"
    ws["A1"].font = Font(name=FONT_MAIN, size=14, bold=True, color=C_NAVY)
    ws.merge_cells("A1:D1")
    ws.row_dimensions[1].height = 28

    intro = [
        ("评测目的", "独立于自动确定性校验器，由材料学科领域专家对 4 个候选系统自动抽取的结构化知识单元进行双盲质量评估（每个系统分层抽样 40 条，共 160 条，已去标识并完全打乱顺序）。"),
        ("盲评流程", "请 2 位评审专家分别在「盲评打分表_评审人A」和「盲评打分表_评审人B」中独立打分，切勿互相讨论。每条单元已附带对应教材页原文节选，无需翻阅纸质教材即可直接核对。"),
        ("预计耗时", "每条约 40–60 秒，160 条约 1.5–2.5 小时；可分 2–3 次完成，请保存原文件。"),
    ]
    for r, (k, v) in enumerate(intro, 3):
        ws.cell(r, 1, k).font = Font(name=FONT_MAIN, size=10, bold=True, color=C_NAVY)
        ws.cell(r, 1).fill = PatternFill("solid", fgColor=C_LIGHT)
        ws.cell(r, 2, v).font = Font(name=FONT_MAIN, size=10)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
        ws.cell(r, 2).alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[r].height = 34

    headers = ["评分维度（1–5分，整数）", "1 分（差）", "3 分（中等/可用）", "5 分（优秀/直接可用）"]
    r0 = 7
    for c, h in enumerate(headers, 1):
        cell = ws.cell(r0, c, h)
        cell.font = Font(name=FONT_MAIN, size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=C_NAVY)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_HDR
    ws.row_dimensions[r0].height = 26

    rubric = [
        ("① 科学准确性\n(Scientific Accuracy)",
         "存在明显科学错误、公式/量纲错误、数值错位或与教材原文矛盾。",
         "核心概念基本正确，但存在表述不严谨、条件遗漏或轻微细节偏差。",
         "定义、公式、符号、物理量纲与适用条件完全准确，严格忠实于教材原文。"),
        ("② 教学可用性\n(Pedagogical Utility)",
         "内容支离破碎、照抄无意义片段或过于空泛，无法辅助学生学习/复习。",
         "有一定参考价值，但教师需较多修改补充才能用于课件或知识库。",
         "提炼精准、逻辑清晰、重点突出，可直接作为高质量课程知识条目供教学与复习。"),
        ("③ 结构与溯源清晰度\n(Structure & Traceability)",
         "类型归类错误、字段混乱，或引文与页码原文无关/无法快速定位核验。",
         "分类与字段大体合理，引文可大致定位到原文但不够精确或偏冗长。",
         "单元类型准确、字段规范完整，所附逐字引文能一眼在右侧原文中精准定位核验。"),
        ("④ 综合质量\n(Overall Quality)",
         "不可用，需彻底重写。",
         "勉强可用，需小幅人工修订。",
         "出版级/教材级质量，无需修改即可入库。"),
    ]
    for i, row_vals in enumerate(rubric, r0 + 1):
        for c, val in enumerate(row_vals, 1):
            cell = ws.cell(i, c, val)
            cell.font = Font(name=FONT_MAIN, size=9.5, bold=(c == 1))
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            cell.border = BORDER_CELL
            if c == 1:
                cell.fill = PatternFill("solid", fgColor=C_LIGHT)
        ws.row_dimensions[i].height = 48

    widths = [24, 34, 36, 38]
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(c)].width = w


def build_rating_sheet(ws, title: str, items: list[dict]):
    ws.title = title
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "盲评编号",
        "单元类型",
        "知识单元标题",
        "知识单元结构化内容",
        "所附逐字引文与页码",
        "对应教材页原文节选（供直接核验）",
        "① 科学准确性\n(1-5)",
        "② 教学可用性\n(1-5)",
        "③ 结构与溯源\n(1-5)",
        "④ 综合质量\n(1-5)",
        "备注（可选）",
    ]
    for c, h in enumerate(headers, 1):
        cell = ws.cell(1, c, h)
        cell.font = Font(name=FONT_MAIN, size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=C_NAVY if c <= 6 else C_SLATE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_HDR
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "D2"

    dv = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    dv.promptTitle = "评分（1–5）"
    dv.prompt = "请选择 1（差）到 5（优秀）之间的整数"
    ws.add_data_validation(dv)

    for r_idx, it in enumerate(items, 2):
        vals = [
            it["blind_id"],
            it["type"],
            it["title"],
            it["content"],
            it["quotes"],
            it["source_excerpt"],
            None,
            None,
            None,
            None,
            None,
        ]
        for c, v in enumerate(vals, 1):
            cell = ws.cell(r_idx, c, v)
            cell.font = Font(name=FONT_MAIN, size=9.5, bold=(c in (1, 3)))
            cell.border = BORDER_CELL
            if c in (1, 2):
                cell.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
            elif c <= 6:
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                if c <= 10:
                    cell.fill = PatternFill("solid", fgColor=C_INPUT)
                    dv.add(cell)

        # Estimate comfortable row height from text lengths
        max_lines = max(
            len(it["content"]) // 28 + it["content"].count("\n") + 1,
            len(it["source_excerpt"]) // 34 + it["source_excerpt"].count("\n") + 1,
            len(it["quotes"]) // 22 + it["quotes"].count("\n") + 1,
        )
        ws.row_dimensions[r_idx].height = min(max(46, max_lines * 14), 195)

    widths = [11, 16, 20, 42, 30, 48, 13, 13, 13, 13, 20]
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(c)].width = w


def main():
    items = json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))
    wb = Workbook()
    build_rubric_sheet(wb.active)
    build_rating_sheet(wb.create_sheet(), "盲评打分表_评审人A", items)
    build_rating_sheet(wb.create_sheet(), "盲评打分表_评审人B", items)
    wb.save(OUT_XLSX)

    key = {
        it["blind_id"]: {
            "system_tag": it["system_tag"],
            "system_label": it["system_label"],
            "unit_id": it["unit_id"],
            "type": it["type"],
            "topic": it["topic"],
            "title": it["title"],
        }
        for it in items
    }
    OUT_KEY.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {OUT_XLSX} ({len(items)} blinded units x 2 raters)")
    print(f"Saved private key to {OUT_KEY}")


if __name__ == "__main__":
    main()
