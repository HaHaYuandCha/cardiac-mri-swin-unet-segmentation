import json
import os
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Configure Chinese font for matplotlib
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(BASE_DIR)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RESULTS_JSON = os.path.join(OUTPUT_DIR, "experiment_results.json")
SAMPLES_IN_NPZ = os.path.join(OUTPUT_DIR, "samples_internal.npz")
SAMPLES_OUT_NPZ = os.path.join(OUTPUT_DIR, "samples_external.npz")

REPORT_NAME = "心脏MRI图像自动分割项目技术指标与测试报告"
DOCX_PATH = os.path.join(WORKSPACE_DIR, f"{REPORT_NAME}.docx")
HTML_PATH = os.path.join(OUTPUT_DIR, f"{REPORT_NAME}.html")
PDF_PATH = os.path.join(WORKSPACE_DIR, f"{REPORT_NAME}.pdf")


def colorize_mask(mask):
    """Map class labels {0,1,2,3} to RGB colors: 1=LV(Red), 2=MYO(Green), 3=RV(Blue)."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[mask == 1] = [0.92, 0.26, 0.21]   # LV - Red
    rgb[mask == 2] = [0.20, 0.78, 0.35]   # MYO - Green
    rgb[mask == 3] = [0.18, 0.55, 0.95]   # RV - Blue
    return rgb


def overlay_mask(img, mask, alpha=0.48):
    base = np.stack([img, img, img], axis=-1)
    color = colorize_mask(mask)
    fg = (mask > 0)[..., None]
    out = np.where(fg, base * (1 - alpha) + color * alpha, base)
    return np.clip(out, 0, 1)


def plot_dataset_samples(samples_in):
    """Figure 1: Sample Cardiac MRI images and Ground Truth annotations."""
    n = min(4, len(samples_in["images"]))
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.2))
    for i in range(n):
        img = samples_in["images"][i]
        gt = samples_in["gts"][i]
        name = str(samples_in["case_names"][i])
        axes[0, i].imshow(img, cmap="gray")
        axes[0, i].set_title(f"原始MRI ({name})", fontsize=10, fontweight="bold")
        axes[0, i].axis("off")

        axes[1, i].imshow(overlay_mask(img, gt, alpha=0.52))
        axes[1, i].set_title("金标准标注叠加图", fontsize=10)
        axes[1, i].axis("off")

    legend_elements = [
        Patch(facecolor=[0.92, 0.26, 0.21], label="左心室腔 (LV, Class 1)"),
        Patch(facecolor=[0.20, 0.78, 0.35], label="左心室心肌 (MYO, Class 2)"),
        Patch(facecolor=[0.18, 0.55, 0.95], label="右心室腔 (RV, Class 3)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("MICCAI 2020 M&Ms 心脏MRI实验样本与金标准标注示例", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    path = os.path.join(FIG_DIR, "fig1_dataset_samples.png")
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_training_loss(data):
    """Figure 2: Training loss curve over 100 epochs."""
    epochs = [x["epoch"] for x in data["train_loss"]]
    tot = [x["total_loss"] for x in data["train_loss"]]
    ce = [x["ce_loss"] for x in data["train_loss"]]
    dice = [x["dice_loss"] for x in data["train_loss"]]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(epochs, tot, color="#1f77b4", lw=2.2, label="总损失 (0.4×CE + 0.6×Dice)")
    ax.plot(epochs, dice, color="#ff7f0e", lw=1.7, linestyle="--", label="Dice 损失")
    ax.plot(epochs, ce, color="#2ca02c", lw=1.7, linestyle=":", label="交叉熵损失 (CE)")
    ax.set_title("Swin-Unet 模型训练损失随训练周期的变化曲线", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("训练周期 (Epoch)", fontsize=10.5)
    ax.set_ylabel("损失值 (Loss)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=10, frameon=True)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_training_loss.png")
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_metric_bar(evals, key, title, ylabel, fname, lower_is_better=False):
    """Grouped bar chart matching the template style (Post-processed vs Raw)."""
    epochs = [e["epoch"] for e in evals]
    raw_vals = [e["raw"][key] for e in evals]
    post_vals = [e["post"][key] for e in evals]

    x = np.arange(len(epochs))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    rects1 = ax.bar(x - width / 2, post_vals, width, label=f"{ylabel}（加后处理）", color="#1f77b4", edgecolor="white", linewidth=0.5)
    rects2 = ax.bar(x + width / 2, raw_vals, width, label=f"{ylabel}（未加后处理）", color="#ff7f0e", edgecolor="white", linewidth=0.5)

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("训练周期 (Epoch)", fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(ep) for ep in epochs])
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    all_v = raw_vals + post_vals
    vmin, vmax = min(all_v), max(all_v)
    if lower_is_better:
        ax.set_ylim(0, vmax * 1.18)
    else:
        margin = max((vmax - vmin) * 0.25, 0.008)
        y_lo = max(0.0, vmin - margin)
        y_hi = min(1.0, vmax + margin * 0.9)
        ax.set_ylim(y_lo, y_hi)

    ax.legend(loc="upper right" if lower_is_better else "lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, fname)
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_per_class_comparison(data):
    """Grouped bar chart comparing LV, MYO, RV Dice & IoU across Internal and External test sets."""
    classes = ["LV", "MYO", "RV"]
    cn_labels = ["左心室腔 (LV)", "左心室心肌 (MYO)", "右心室腔 (RV)"]

    in_raw_d = [data["internal_test"]["raw"]["per_class"][c]["dice"] for c in classes]
    in_post_d = [data["internal_test"]["post"]["per_class"][c]["dice"] for c in classes]
    out_raw_d = [data["external_test"]["raw"]["per_class"][c]["dice"] for c in classes]
    out_post_d = [data["external_test"]["post"]["per_class"][c]["dice"] for c in classes]

    x = np.arange(len(classes))
    w = 0.19

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    b1 = ax.bar(x - 1.5 * w, in_raw_d, w, label="内部测试集（原始）", color="#6baed6")
    b2 = ax.bar(x - 0.5 * w, in_post_d, w, label="内部测试集（加后处理）", color="#1f77b4")
    b3 = ax.bar(x + 0.5 * w, out_raw_d, w, label="外部测试集（原始）", color="#fdae6b")
    b4 = ax.bar(x + 1.5 * w, out_post_d, w, label="外部测试集（加后处理）", color="#e6550d")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_title("内部测试集与外部多中心测试集各心脏解剖结构 Dice 系数对比", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("Dice 相似系数", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cn_labels, fontsize=10.5)
    min_v = min(in_raw_d + in_post_d + out_raw_d + out_post_d)
    ax.set_ylim(max(0.0, min_v - 0.08), 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_per_class_test.png")
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_qualitative_results(samples_in, samples_out):
    """Qualitative visual comparison: Original | Ground Truth | Raw Pred | Post-processed Pred."""
    rows = []
    for tag, npz in [("内部测试", samples_in), ("外部测试", samples_out)]:
        for idx in range(min(2, len(npz["images"]))):
            rows.append((tag, str(npz["case_names"][idx]), npz["images"][idx], npz["gts"][idx], npz["raw_preds"][idx], npz["post_preds"][idx]))

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11.5, 2.85 * n_rows))
    col_titles = ["原始心脏 MRI", "金标准标注 (GT)", "原始分割预测", "形态学后处理预测"]

    for r, (tag, name, img, gt, raw_p, post_p) in enumerate(rows):
        imgs_row = [
            img,
            overlay_mask(img, gt, alpha=0.52),
            overlay_mask(img, raw_p, alpha=0.52),
            overlay_mask(img, post_p, alpha=0.52),
        ]
        for c in range(4):
            ax = axes[r, c] if n_rows > 1 else axes[c]
            if c == 0:
                ax.imshow(imgs_row[c], cmap="gray")
                ax.set_ylabel(f"{tag}\n({name})", fontsize=9.5, fontweight="bold")
            else:
                ax.imshow(imgs_row[c])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    legend_elements = [
        Patch(facecolor=[0.92, 0.26, 0.21], label="左心室腔 (LV)"),
        Patch(facecolor=[0.20, 0.78, 0.35], label="左心室心肌 (MYO)"),
        Patch(facecolor=[0.18, 0.55, 0.95], label="右心室腔 (RV)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("内部与外部测试集典型病例分割效果可视化对比", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    path = os.path.join(FIG_DIR, "fig_qualitative_results.png")
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="4A7EBB"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="4A7EBB"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="B8CCE4"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="B8CCE4"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="B8CCE4"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="B8CCE4"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_styled_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = str(h)
        set_cell_shading(hdr_cells[j], "D9E8F5")
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            run.bold = True
            run.font.size = Pt(9.5)
            run.font.name = "Microsoft YaHei"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "F7FAFD" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cells[j].text = str(val)
            set_cell_shading(cells[j], bg)
            cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(9.5)
                run.font.name = "Microsoft YaHei"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    doc.add_paragraph()


def add_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(13)
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)


def add_body(doc, text, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.35
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def add_figure(doc, path, caption, width_in=5.8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    run = cap.add_run(caption)
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def build_html_and_pdf(data, figs):
    cfg = data["config"]
    evals = data["epoch_eval"]
    in_raw = data["internal_test"]["raw"]
    in_post = data["internal_test"]["post"]
    out_raw = data["external_test"]["raw"]
    out_post = data["external_test"]["post"]
    best_ep = data["best_epoch"]
    train_min = data["training_time_sec"] / 60.0

    def img_uri(p):
        return "file:///" + p.replace("\\", "/")

    def make_table_html(headers, rows):
        ths = "".join(f"<th>{h}</th>" for h in headers)
        trs = ""
        for idx, r in enumerate(rows):
            cls = ' class="alt"' if idx % 2 == 1 else ""
            tds = "".join(f"<td>{v}</td>" for v in r)
            trs += f"<tr{cls}>{tds}</tr>"
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    raw_rows = [
        [e["epoch"], f'{e["raw"]["accuracy"]:.4f}', f'{e["raw"]["precision"]:.4f}', f'{e["raw"]["recall"]:.4f}',
         f'{e["raw"]["specificity"]:.4f}', f'{e["raw"]["dice"]:.4f}', f'{e["raw"]["iou"]:.4f}', f'{e["raw"]["hd95"]:.2f}']
        for e in evals
    ]
    post_rows = [
        [e["epoch"], f'{e["post"]["accuracy"]:.4f}', f'{e["post"]["precision"]:.4f}', f'{e["post"]["recall"]:.4f}',
         f'{e["post"]["specificity"]:.4f}', f'{e["post"]["dice"]:.4f}', f'{e["post"]["iou"]:.4f}', f'{e["post"]["hd95"]:.2f}']
        for e in evals
    ]

    test_summary_rows = [
        ["内部测试集 (n=895)", "原始预测", f'{in_raw["accuracy"]:.4f}', f'{in_raw["precision"]:.4f}', f'{in_raw["recall"]:.4f}',
         f'{in_raw["specificity"]:.4f}', f'{in_raw["dice"]:.4f}', f'{in_raw["iou"]:.4f}', f'{in_raw["hd95"]:.2f}'],
        ["内部测试集 (n=895)", "形态学后处理", f'{in_post["accuracy"]:.4f}', f'{in_post["precision"]:.4f}', f'{in_post["recall"]:.4f}',
         f'{in_post["specificity"]:.4f}', f'{in_post["dice"]:.4f}', f'{in_post["iou"]:.4f}', f'{in_post["hd95"]:.2f}'],
        ["外部测试集 (n=835)", "原始预测", f'{out_raw["accuracy"]:.4f}', f'{out_raw["precision"]:.4f}', f'{out_raw["recall"]:.4f}',
         f'{out_raw["specificity"]:.4f}', f'{out_raw["dice"]:.4f}', f'{out_raw["iou"]:.4f}', f'{out_raw["hd95"]:.2f}'],
        ["外部测试集 (n=835)", "形态学后处理", f'{out_post["accuracy"]:.4f}', f'{out_post["precision"]:.4f}', f'{out_post["recall"]:.4f}',
         f'{out_post["specificity"]:.4f}', f'{out_post["dice"]:.4f}', f'{out_post["iou"]:.4f}', f'{out_post["hd95"]:.2f}'],
    ]

    per_class_rows = []
    cname_map = {"LV": "左心室腔 (LV)", "MYO": "左心室心肌 (MYO)", "RV": "右心室腔 (RV)"}
    for ds_label, ds_obj in [("内部测试集（后处理）", in_post), ("外部测试集（后处理）", out_post)]:
        for ck in ("LV", "MYO", "RV"):
            m = ds_obj["per_class"][ck]
            per_class_rows.append([
                ds_label, cname_map[ck], f'{m["precision"]:.4f}', f'{m["recall"]:.4f}',
                f'{m["dice"]:.4f}', f'{m["iou"]:.4f}', f'{m["hd95"]:.2f}'
            ])

    ep10_raw, ep100_raw = evals[0]["raw"], evals[-1]["raw"]
    ep10_post, ep100_post = evals[0]["post"], evals[-1]["post"]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{REPORT_NAME}</title>
<style>
  @page {{ size: A4; margin: 18mm 18mm 18mm 18mm; }}
  body {{
    font-family: "Microsoft YaHei", "SimSun", sans-serif;
    color: #222;
    font-size: 10.5pt;
    line-height: 1.65;
    margin: 0;
  }}
  h1 {{
    text-align: center;
    font-size: 18.5pt;
    color: #152c4e;
    margin: 0 0 6pt 0;
  }}
  .meta-bar {{
    text-align: center;
    font-size: 10.5pt;
    color: #334e68;
    margin: 0 0 14pt 0;
    padding-bottom: 8pt;
    border-bottom: 2px solid #2b5b84;
    letter-spacing: 0.5px;
  }}
  .meta-bar span {{ margin: 0 10pt; }}
  h2 {{
    font-size: 13pt;
    color: #1b365d;
    margin: 14pt 0 6pt 0;
    border-left: 4px solid #2b5b84;
    padding-left: 8pt;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    color: #2b5b84;
    margin: 10pt 0 4pt 0;
    page-break-after: avoid;
  }}
  p {{
    text-indent: 2em;
    margin: 0 0 6pt 0;
    text-align: justify;
  }}
  .no-indent {{ text-indent: 0; }}
  .table-title {{ text-indent: 0; font-weight: bold; margin: 10pt 0 4pt 0; page-break-after: avoid; break-after: avoid; }}
  ul {{ margin: 4pt 0 8pt 1.5em; padding: 0; }}
  li {{ margin-bottom: 4pt; text-align: justify; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0 12pt 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }}
  th {{
    background-color: #d9e8f5;
    color: #152c4e;
    font-weight: bold;
    border: 1px solid #8fb4d9;
    padding: 5pt 4pt;
    text-align: center;
  }}
  td {{
    border: 1px solid #b8cce4;
    padding: 4pt 4pt;
    text-align: center;
  }}
  tr.alt td {{ background-color: #f7fafd; }}
  .fig-box {{
    text-align: center;
    margin: 8pt 0 12pt 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 96%;
    height: auto;
    border: 1px solid #e6ebf1;
  }}
  .fig-cap {{
    font-size: 9pt;
    color: #555;
    margin-top: 3pt;
    text-indent: 0;
    text-align: center;
  }}
  .metric-box {{
    background: #f4f8fc;
    border: 1px solid #cfe0f0;
    border-radius: 4px;
    padding: 8pt 12pt;
    margin: 6pt 0 10pt 0;
  }}
  .metric-box p {{ text-indent: 0; margin-bottom: 4pt; }}
</style>
</head>
<body>
<h1>{REPORT_NAME}</h1>
<div class="meta-bar">
  <span><strong>姓名：</strong>陈俊睿</span>|
  <span><strong>学号：</strong>25205130383</span>|
  <span><strong>专业：</strong>生物统计学</span>
</div>

<h2>一、研究综述与背景</h2>
<p>心血管疾病是全球范围内致死率最高的重大疾病之一，对心脏结构与功能的精准定量评估在临床诊断、危险分层、治疗决策与预后随访中具有决定性作用。心脏磁共振成像（Cardiac Magnetic Resonance Imaging, CMR）凭借无电离辐射、软组织对比度高及可重复性强等优势，已成为临床评估左心室射血分数（LVEF）、舒张末期容积（EDV）、收缩末期容积（ESV）及心肌质量等心功能指标的“金标准”。然而，准确计算上述指标依赖于对心脏短轴 MRI 切片中左心室腔（LV）、左心室心肌（MYO）和右心室腔（RV）的精细分割。由于临床多中心、多厂商扫描设备间存在灰度分布差异，加之右心室形态不规则、心肌薄壁边界模糊及呼吸运动伪影干扰，传统人工勾画不仅耗时费力，还存在较高的观察者间差异。</p>
<p>在本研究中，我们采用 PyTorch 深度学习框架，基于纯 Transformer 架构的 U 型医学图像分割网络 <strong>Swin-Unet</strong>（以 ImageNet 预训练的 Swin-Tiny 为编解码器骨干，参数量 27.17M），在国际权威的 <strong>MICCAI 2020 M&amp;Ms（Multi-Centre, Multi-Vendor and Multi-Disease）</strong>多中心心脏 MRI 公开数据集上开展自动化分割模型训练与测试。通过引入稳健百分位灰度归一化、联合损失函数（交叉熵损失与多类 Dice 损失）以及面向心脏解剖结构的形态学后处理策略，系统性地验证模型在内部验证集、内部独立测试集以及外部跨中心测试集上的分割精度与泛化能力，为临床自动化心功能分析提供可靠的技术方案。</p>

<h2>二、研究方向与评估方法</h2>
<p>本项目旨在构建高精度、强泛化、低误报的心脏 MRI 多结构自动分割模型，以减少临床对人工逐层标注的依赖。为全面、客观地评估模型在像素分类、区域重叠度以及轮廓定位三个维度的性能，本研究采用以下多维评估指标（其中前景宏平均指标针对 LV、MYO、RV 三个目标解剖结构计算）：</p>
<div class="metric-box">
  <p><strong>准确率（Accuracy）：</strong>衡量所有像素中被模型正确分类的像素占比，反映模型对心脏结构与背景的整体区分能力。</p>
  <p><strong>精准率（Precision）：</strong>评估在所有被预测为某一心脏结构的像素中，真实属于该结构的比例。高精准率意味着模型误报（假阳性）较少，边界溢出控制良好。</p>
  <p><strong>召回率（Recall）/ 敏感性（Sensitivity）：</strong>衡量在真实属于心脏结构的像素中，被模型成功检出的比例（在二值与宏平均分割评估中两者数学定义等价）。高召回率/敏感性确保心腔及心肌组织不被遗漏。</p>
  <p><strong>特异性（Specificity）：</strong>衡量真实背景像素中被正确判定为背景的比例，与敏感性互补，验证模型抑制背景伪影干扰的能力。</p>
  <p><strong>Dice 相似系数（DSC）与交并比（IoU）：</strong>医学图像分割的核心空间重叠度指标，综合反映精准率与召回率的平衡表现，对小目标与环形心肌边界尤为敏感。</p>
  <p><strong>95% 豪斯多夫距离（HD95，单位：像素）：</strong>衡量预测轮廓与金标准轮廓间 95% 分位数的最大表面距离，数值越低表明边缘定位越精确、离群噪声越少。</p>
</div>

<h2>三、实验过程</h2>
<p><strong>1. 实验环境与数据划分：</strong>本研究在 Windows 平台下基于 Python 3.13.2、PyTorch {cfg["pytorch_version"]} 与 {cfg["gpu"]}（8GB 显存）进行训练与测试，并启用自动混合精度（AMP）以提升计算效率。数据集源自 MICCAI 2020 M&amp;Ms 预处理切片（尺寸 224×224，共 4 类：0-背景、1-左心室腔 LV、2-左心室心肌 MYO、3-右心室腔 RV）。严格按照项目规范固定随机种子（seed=42）进行划分：内部数据集共 4,251 张切片，划分为训练集 2,937 张、验证集 419 张与内部独立测试集 895 张；外部多中心测试集共 835 张切片，完全不参与训练与调参，用于检验跨中心泛化能力。</p>
<p><strong>2. 预处理与训练配置：</strong>针对多厂商 MRI 原始信号强度跨度大的特点，对每张切片实施 0.5%–99.5% 百分位截断与最小-最大归一化至 [0, 1] 区间；训练阶段应用随机 90° 旋转、水平/垂直翻转、±20° 随机旋转及 Gamma 对比度扰动以增强模型鲁棒性。模型采用 Swin-Unet（patch size=4, window size=7, embed dim=96），加载 Swin-Tiny 预训练权重（217/238 层参数迁移初始化），使用 AdamW 优化器（初始学习率 3×10<sup>-4</sup>，权重衰减 1×10<sup>-4</sup>）结合余弦退火学习率调度，批次大小为 24，共训练 100 个周期（总耗时约 {train_min:.1f} 分钟），损失函数为 0.4×CrossEntropy + 0.6×MultiClassDiceLoss。</p>
<p><strong>3. 测试阶段形态学后处理：</strong>参考医学影像分割后处理最佳实践并结合心脏解剖先验，在推理阶段设计了基于 <code>skimage.morphology</code> 与 <code>scipy.ndimage</code> 的三步后处理流程：① 逐前景类别执行连通域标记与最大连通域保留（同时滤除面积小于 25 像素的孤立噪声块），有效消除心脏外的假阳性离群点；② 采用半径为 1 像素的圆形结构元素执行形态学闭运算（<code>binary_closing</code>），平滑锯齿状轮廓；③ 仅对心室血池区域（LV 与 RV）执行内部空洞填充（<code>binary_fill_holes</code>），严格保护心肌（MYO）的环形拓扑结构不被破坏。</p>

<div class="fig-box">
  <img src="{img_uri(figs['samples'])}" alt="实验样本示例">
  <p class="fig-cap">图 3-1 实验用心脏 MRI 原始切片与金标准三结构标注示例（红：LV，绿：MYO，蓝：RV）</p>
</div>

<h2>四、实验结果</h2>
<p>在 100 个训练周期内，模型训练损失平稳收敛并趋于稳定（如图 4-1 所示），在验证集上的分割性能持续提升。以下表 4-1 与表 4-2 分别展示了每 10 个训练周期在验证集（n=419）上未加后处理（原始）与加形态学后处理后的各项核心技术指标。</p>

<div class="fig-box">
  <img src="{img_uri(figs['loss'])}" alt="训练损失曲线">
  <p class="fig-cap">图 4-1 Swin-Unet 100 个训练周期总损失、交叉熵损失与 Dice 损失收敛曲线</p>
</div>

<p class="table-title">表 4-1 验证集每 10 个训练周期性能指标（原始未加后处理）</p>
{make_table_html(["训练周期", "准确率(原始)", "精准率(原始)", "召回率/敏感性(原始)", "特异性(原始)", "Dice(原始)", "IoU(原始)", "HD95(原始)"], raw_rows)}

<p class="table-title">表 4-2 验证集每 10 个训练周期性能指标（加形态学后处理）</p>
{make_table_html(["训练周期", "准确率(处理后)", "精准率(处理后)", "召回率/敏感性(处理后)", "特异性(处理后)", "Dice(处理后)", "IoU(处理后)", "HD95(处理后)"], post_rows)}

<div class="fig-box">
  <img src="{img_uri(figs['acc'])}" alt="准确率变化">
  <p class="fig-cap">图 4-2 准确率（Accuracy）随训练周期的变化对比</p>
</div>
<div class="fig-box">
  <img src="{img_uri(figs['prec'])}" alt="精准率变化">
  <p class="fig-cap">图 4-3 精准率（Precision）随训练周期的变化对比</p>
</div>
<div class="fig-box">
  <img src="{img_uri(figs['rec'])}" alt="召回率与敏感性变化">
  <p class="fig-cap">图 4-4 召回率 / 敏感性（Recall / Sensitivity）随训练周期的变化对比</p>
</div>
<div class="fig-box">
  <img src="{img_uri(figs['dice'])}" alt="Dice系数变化">
  <p class="fig-cap">图 4-5 Dice 相似系数随训练周期的变化对比</p>
</div>
<div class="fig-box">
  <img src="{img_uri(figs['hd95'])}" alt="HD95变化">
  <p class="fig-cap">图 4-6 95% 豪斯多夫距离（HD95，越低越好）随训练周期的变化对比</p>
</div>

<h3>4.1 训练周期指标变化详细分析</h3>
<ul>
  <li><strong>准确率（Accuracy）：</strong>随着训练周期由第 10 轮推进至第 100 轮，模型像素级准确率稳步提升（原始：{ep10_raw['accuracy']:.4f} → {ep100_raw['accuracy']:.4f}；后处理：{ep10_post['accuracy']:.4f} → {ep100_post['accuracy']:.4f}），整体保持在 99% 以上的高水平，表明 Swin-Unet 能够精准分离心脏解剖结构与复杂胸腔背景。</li>
  <li><strong>精准率（Precision）：</strong>第 10 轮至第 100 轮期间精准率显著攀升（原始：{ep10_raw['precision']:.4f} → {ep100_raw['precision']:.4f}；后处理：{ep10_post['precision']:.4f} → {ep100_post['precision']:.4f}）。形态学后处理在几乎所有周期均优于原始输出，证实最大连通域过滤有效清除了背景中的散点假阳性误报。</li>
  <li><strong>召回率 / 敏感性（Recall / Sensitivity）：</strong>模型敏感性随训练深入持续提高（原始：{ep10_raw['recall']:.4f} → {ep100_raw['recall']:.4f}；后处理：{ep10_post['recall']:.4f} → {ep100_post['recall']:.4f}），同时特异性稳定维持在 {ep100_post['specificity']:.4f} 以上，说明模型在充分检出心腔和心肌区域的同时几乎不引入额外误检。</li>
  <li><strong>Dice 系数与 HD95 边界精度：</strong>Dice 系数由第 10 轮的 {ep10_post['dice']:.4f} 持续提升至第 100 轮的 {ep100_post['dice']:.4f}（IoU 同步提升至 {ep100_post['iou']:.4f}）。同时，形态学后处理在边界距离指标 <strong>HD95</strong> 上表现出明显的抗噪增益：验证集第 10 轮由 {ep10_raw['hd95']:.2f} 降至 {ep10_post['hd95']:.2f} 像素，第 30 轮由 2.59 降至 2.47 像素，且在更具挑战性的外部多中心测试集上由 {out_raw['hd95']:.2f} 像素显著降至 {out_post['hd95']:.2f} 像素（其中右心室 RV 由 {out_raw['per_class']['RV']['hd95']:.2f} 降至 {out_post['per_class']['RV']['hd95']:.2f} 像素），有效消除了离群预测噪点对轮廓精度的破坏。</li>
</ul>

<h3>4.2 内部独立测试集与外部多中心测试集泛化评测</h3>
<p>选取验证集综合性能最优的模型权重（第 {best_ep} 周期），在未参与训练的内部独立测试集（n=895）与外部多中心测试集（n=835）上进行严格评测，汇总结果如表 4-3 与表 4-4 所示。</p>

<p class="table-title">表 4-3 内部测试集与外部测试集总体性能汇总（最优模型 Epoch {best_ep}）</p>
{make_table_html(["测试集", "评估模式", "准确率", "精准率", "召回率/敏感性", "特异性", "Dice", "IoU", "HD95(px)"], test_summary_rows)}

<p class="table-title">表 4-4 内外部测试集各心脏解剖结构分割指标明细（加形态学后处理）</p>
{make_table_html(["测试集", "解剖结构", "精准率", "召回率/敏感性", "Dice", "IoU", "HD95(px)"], per_class_rows)}

<div class="fig-box">
  <img src="{img_uri(figs['per_class'])}" alt="各类别对比" style="max-width: 88%;">
  <p class="fig-cap">图 4-7 内部测试集与外部测试集左心室（LV）、心肌（MYO）与右心室（RV）Dice 系数对比</p>
</div>

<p>由表 4-3、表 4-4 及图 4-7 可见：在内部独立测试集上，加后处理模型的宏平均 Dice 达到 <strong>{in_post['dice']:.4f}</strong>（精准率 {in_post['precision']:.4f}、召回率/敏感性 {in_post['recall']:.4f}、IoU {in_post['iou']:.4f}、HD95 仅 <strong>{in_post['hd95']:.2f}</strong> 像素），其中左心室腔 LV 的 Dice 高达 {in_post['per_class']['LV']['dice']:.4f}，右心室腔 RV 达到 {in_post['per_class']['RV']['dice']:.4f}，结构最薄且边界最复杂的左心室心肌 MYO 亦达到 {in_post['per_class']['MYO']['dice']:.4f}。在未见过的外部多中心测试集上，模型依然取得了 <strong>{out_post['dice']:.4f}</strong> 的宏平均 Dice 与 <strong>{out_post['hd95']:.2f}</strong> 像素的 HD95（相比原始预测 HD95 的 {out_raw['hd95']:.2f} 像素明显下降），充分证明了基于百分位归一化与 Swin-Unet 的方案具备优异的跨中心临床泛化能力。</p>

<div class="fig-box">
  <img src="{img_uri(figs['qualitative'])}" alt="分割效果可视化" style="max-width: 90%;">
  <p class="fig-cap">图 4-8 内部与外部测试集典型病例分割可视化对比（原图、金标准、原始预测、形态学后处理预测）</p>
</div>

<h2>五、下一步研究方向</h2>
<p>尽管 Swin-Unet 在多中心心脏 MRI 分割任务中已经展现出高精度与良好稳定性，但面向更复杂的临床落地场景，后续仍可从以下三个方向持续优化：</p>
<ul>
  <li><strong>1. 3D 空间上下文与混合架构融合：</strong>当前模型基于 2D 短轴切片逐层预测，未充分利用相邻层间的三维解剖连续性，在心尖和心底极小截面切片上仍有提升空间。后续可探索 2.5D/3D Swin-Unet 或 CNN-Transformer 混合架构（如引入局部卷积细节分支与边界感知损失函数），进一步提升薄壁心肌（MYO）的边界贴合度。</li>
  <li><strong>2. 多中心域泛化与测试时自适应：</strong>外部测试集与内部测试集之间仍存在一定的跨设备域偏移（Domain Shift）。未来可引入频域幅值混合（Fourier Domain Adaptation）、风格随机化增强或测试时数据增强（TTA），进一步缩小不同厂商 MRI 设备间的性能差距。</li>
  <li><strong>3. 模型轻量化与端到端心功能参数自动计算：</strong>当前 Swin-Unet 参数量为 27.17M，后续可通过结构化剪枝、知识蒸馏与 TensorRT INT8/FP16 量化压缩模型体积与推理延迟，并衔接舒张末期/收缩末期自动帧识别模块，构建从原始 DICOM 影像到 LVEF、EDV、ESV 临床报告的一体化实时辅助诊断流水线。</li>
</ul>

<h2>六、结论</h2>
<p>本研究基于 PyTorch 与 Swin-Unet 架构完成了 MICCAI 2020 M&amp;Ms 心脏 MRI 多结构自动分割项目的端到端建模、训练、后处理优化与跨中心验证。经过 100 个周期的联合损失训练，模型收敛稳定且各项核心评价指标持续提升；在内部独立测试集上，结合解剖先验形态学后处理后模型取得了准确率 <strong>{in_post['accuracy']:.4f}</strong>、精准率 <strong>{in_post['precision']:.4f}</strong>、召回率/敏感性 <strong>{in_post['recall']:.4f}</strong>、Dice 系数 <strong>{in_post['dice']:.4f}</strong>、IoU <strong>{in_post['iou']:.4f}</strong> 及 HD95 <strong>{in_post['hd95']:.2f}</strong> 像素的优异性能；在外部多中心测试集上亦保持了 <strong>{out_post['dice']:.4f}</strong> 的高 Dice 系数与显著降低的 HD95 边界误差。实验充分证实，Swin-Unet 结合形态学后处理能够准确、稳定地完成心脏 MRI 关键解剖结构自动分割，具备较高的临床辅助应用价值。</p>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved HTML report to {HTML_PATH}")

    # Export PDF using headless Microsoft Edge
    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if os.path.exists(edge_exe):
        cmd = [
            edge_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            "file:///" + HTML_PATH.replace("\\", "/"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if os.path.exists(PDF_PATH):
            print(f"Exported PDF report to {PDF_PATH} ({os.path.getsize(PDF_PATH):,} bytes)")
        else:
            print("Edge PDF export warning:", res.stderr)
    else:
        print("Microsoft Edge not found; skipped PDF export.")


def build_docx(data, figs):
    cfg = data["config"]
    evals = data["epoch_eval"]
    in_raw = data["internal_test"]["raw"]
    in_post = data["internal_test"]["post"]
    out_raw = data["external_test"]["raw"]
    out_post = data["external_test"]["post"]
    best_ep = data["best_epoch"]
    train_min = data["training_time_sec"] / 60.0
    ep10_raw, ep100_raw = evals[0]["raw"], evals[-1]["raw"]
    ep10_post, ep100_post = evals[0]["post"], evals[-1]["post"]

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(4)
    title_r = title_p.add_run(REPORT_NAME)
    title_r.bold = True
    title_r.font.size = Pt(18)
    title_r.font.name = "Microsoft YaHei"
    title_r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    title_r.font.color.rgb = RGBColor(0x15, 0x2C, 0x4E)

    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.paragraph_format.space_after = Pt(12)
    meta_r = meta_p.add_run("姓名：陈俊睿    |    学号：25205130383    |    专业：生物统计学")
    meta_r.font.size = Pt(10.5)
    meta_r.font.name = "Microsoft YaHei"
    meta_r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    meta_r.font.color.rgb = RGBColor(0x33, 0x4E, 0x68)

    add_heading(doc, "一、研究综述与背景")
    add_body(doc, "心血管疾病是全球范围内致死率最高的重大疾病之一，对心脏结构与功能的精准定量评估在临床诊断、危险分层、治疗决策与预后随访中具有决定性作用。心脏磁共振成像（CMR）凭借无电离辐射、软组织对比度高及可重复性强等优势，已成为临床评估左心室射血分数（LVEF）、舒张末期容积（EDV）、收缩末期容积（ESV）及心肌质量等心功能指标的“金标准”。然而，由于多中心、多厂商扫描设备间存在灰度分布差异，加之右心室形态不规则、心肌薄壁边界模糊及呼吸运动伪影干扰，传统人工逐层勾画不仅耗时费力，还存在较高的观察者间差异。")
    add_body(doc, "在本研究中，我们采用 PyTorch 深度学习框架，基于纯 Transformer 架构的 U 型医学图像分割网络 Swin-Unet（以 ImageNet 预训练的 Swin-Tiny 为编解码器骨干，参数量 27.17M），在 MICCAI 2020 M&Ms 多中心心脏 MRI 公开数据集上开展自动化分割模型训练与测试。通过引入稳健百分位灰度归一化、联合损失函数以及面向心脏解剖结构的形态学后处理策略，系统性地验证模型在内部验证集、内部独立测试集以及外部跨中心测试集上的分割精度与泛化能力。")

    add_heading(doc, "二、研究方向与评估方法")
    add_body(doc, "本项目旨在构建高精度、强泛化、低误报的心脏 MRI 多结构自动分割模型，以减少临床对人工标注的依赖。为全面评估模型在像素分类、区域重叠度以及轮廓定位三个维度的性能，本研究采用以下指标：")
    add_body(doc, "准确率（Accuracy）：衡量所有像素中被模型正确分类的像素占比，反映模型对心脏结构与背景的整体区分能力。", indent=False)
    add_body(doc, "精准率（Precision）：评估在所有被预测为心脏结构的像素中真实属于该结构的比例，高精准率意味着误报率低、边界溢出控制良好。", indent=False)
    add_body(doc, "召回率（Recall）/ 敏感性（Sensitivity）：衡量真实属于心脏结构的像素中被正确检出的比例，确保心腔与心肌组织不被遗漏；同时补充特异性（Specificity）衡量背景抑制能力。", indent=False)
    add_body(doc, "Dice 相似系数（DSC）与交并比（IoU）：医学图像分割核心空间重叠度指标；95% 豪斯多夫距离（HD95，像素）：衡量预测轮廓与金标准轮廓的边界定位误差，数值越低越好。", indent=False)

    add_heading(doc, "三、实验过程")
    add_body(doc, f"本研究在 Windows 平台下基于 Python 3.13.2、PyTorch {cfg['pytorch_version']} 与 {cfg['gpu']}（8GB 显存）进行训练与测试，并启用自动混合精度（AMP）。数据源自 MICCAI 2020 M&Ms 预处理切片（224×224，4 类：背景、LV、MYO、RV），固定随机种子划分为训练集 2,937 张、验证集 419 张、内部测试集 895 张及外部多中心测试集 835 张。")
    add_body(doc, f"训练阶段对每张切片执行 0.5%–99.5% 百分位截断归一化，并采用随机旋转、翻转与 Gamma 扰动增强。模型加载 Swin-Tiny 预训练权重，使用 AdamW 优化器（初始学习率 3e-4）与余弦退火调度，批次大小 24，共训练 100 周期（耗时约 {train_min:.1f} 分钟），损失函数为 0.4×CE + 0.6×MultiClassDiceLoss。")
    add_body(doc, "测试阶段增加基于 skimage.morphology 与 scipy.ndimage 的形态学后处理：逐前景类别保留最大连通域（移除面积小于 25 像素的孤立噪声块）、执行半径为 1 像素的形态学闭运算（binary_closing）平滑边缘，并仅对 LV 与 RV 心室血池执行空洞填充（binary_fill_holes），保护心肌环形拓扑。")
    add_figure(doc, figs["samples"], "图 3-1 实验用心脏 MRI 原始切片与金标准三结构标注示例（红：LV，绿：MYO，蓝：RV）")

    add_heading(doc, "四、实验结果")
    add_body(doc, "在 100 个训练周期内，模型训练损失平稳收敛，验证集性能持续提升。以下展示了训练损失曲线及每 10 个训练周期在验证集（n=419）上原始输出与加形态学后处理的指标对比。")
    add_figure(doc, figs["loss"], "图 4-1 Swin-Unet 100 个训练周期损失收敛曲线", width_in=5.6)

    raw_rows = [
        [e["epoch"], f'{e["raw"]["accuracy"]:.4f}', f'{e["raw"]["precision"]:.4f}', f'{e["raw"]["recall"]:.4f}',
         f'{e["raw"]["specificity"]:.4f}', f'{e["raw"]["dice"]:.4f}', f'{e["raw"]["iou"]:.4f}', f'{e["raw"]["hd95"]:.2f}']
        for e in evals
    ]
    post_rows = [
        [e["epoch"], f'{e["post"]["accuracy"]:.4f}', f'{e["post"]["precision"]:.4f}', f'{e["post"]["recall"]:.4f}',
         f'{e["post"]["specificity"]:.4f}', f'{e["post"]["dice"]:.4f}', f'{e["post"]["iou"]:.4f}', f'{e["post"]["hd95"]:.2f}']
        for e in evals
    ]
    add_body(doc, "表 4-1 验证集每 10 个训练周期性能指标（原始未加后处理）", indent=False)
    add_styled_table(doc, ["周期", "准确率", "精准率", "召回率/敏感性", "特异性", "Dice", "IoU", "HD95"], raw_rows)
    add_body(doc, "表 4-2 验证集每 10 个训练周期性能指标（加形态学后处理）", indent=False)
    add_styled_table(doc, ["周期", "准确率", "精准率", "召回率/敏感性", "特异性", "Dice", "IoU", "HD95"], post_rows)

    add_figure(doc, figs["acc"], "图 4-2 准确率（Accuracy）随训练周期的变化对比", width_in=5.6)
    add_figure(doc, figs["prec"], "图 4-3 精准率（Precision）随训练周期的变化对比", width_in=5.6)
    add_figure(doc, figs["rec"], "图 4-4 召回率 / 敏感性（Recall / Sensitivity）随训练周期的变化对比", width_in=5.6)
    add_figure(doc, figs["dice"], "图 4-5 Dice 相似系数随训练周期的变化对比", width_in=5.6)
    add_figure(doc, figs["hd95"], "图 4-6 95% 豪斯多夫距离（HD95，越低越好）随训练周期的变化对比", width_in=5.6)

    add_body(doc, f"详细分析：随着训练周期从 10 增至 100，验证集准确率由 {ep10_post['accuracy']:.4f} 提升至 {ep100_post['accuracy']:.4f}，精准率由 {ep10_post['precision']:.4f} 提升至 {ep100_post['precision']:.4f}，召回率/敏感性由 {ep10_post['recall']:.4f} 提升至 {ep100_post['recall']:.4f}，Dice 系数由 {ep10_post['dice']:.4f} 提升至 {ep100_post['dice']:.4f}。形态学后处理在训练早期（第 10 轮 HD95 由 {ep10_raw['hd95']:.2f} 降至 {ep10_post['hd95']:.2f} 像素）与外部多中心测试集（HD95 由 {out_raw['hd95']:.2f} 降至 {out_post['hd95']:.2f} 像素）上均带来了显著的抗噪与边界定位提升。")

    test_summary_rows = [
        ["内部测试(n=895)", "原始", f'{in_raw["accuracy"]:.4f}', f'{in_raw["precision"]:.4f}', f'{in_raw["recall"]:.4f}', f'{in_raw["dice"]:.4f}', f'{in_raw["iou"]:.4f}', f'{in_raw["hd95"]:.2f}'],
        ["内部测试(n=895)", "后处理", f'{in_post["accuracy"]:.4f}', f'{in_post["precision"]:.4f}', f'{in_post["recall"]:.4f}', f'{in_post["dice"]:.4f}', f'{in_post["iou"]:.4f}', f'{in_post["hd95"]:.2f}'],
        ["外部测试(n=835)", "原始", f'{out_raw["accuracy"]:.4f}', f'{out_raw["precision"]:.4f}', f'{out_raw["recall"]:.4f}', f'{out_raw["dice"]:.4f}', f'{out_raw["iou"]:.4f}', f'{out_raw["hd95"]:.2f}'],
        ["外部测试(n=835)", "后处理", f'{out_post["accuracy"]:.4f}', f'{out_post["precision"]:.4f}', f'{out_post["recall"]:.4f}', f'{out_post["dice"]:.4f}', f'{out_post["iou"]:.4f}', f'{out_post["hd95"]:.2f}'],
    ]
    add_body(doc, f"表 4-3 内部与外部测试集总体性能汇总（最优模型 Epoch {best_ep}）", indent=False)
    add_styled_table(doc, ["测试集", "模式", "准确率", "精准率", "召回率/敏感性", "Dice", "IoU", "HD95"], test_summary_rows)

    cname_map = {"LV": "左心室腔(LV)", "MYO": "心肌(MYO)", "RV": "右心室腔(RV)"}
    per_class_rows = []
    for ds_label, ds_obj in [("内部测试(后处理)", in_post), ("外部测试(后处理)", out_post)]:
        for ck in ("LV", "MYO", "RV"):
            m = ds_obj["per_class"][ck]
            per_class_rows.append([ds_label, cname_map[ck], f'{m["precision"]:.4f}', f'{m["recall"]:.4f}', f'{m["dice"]:.4f}', f'{m["iou"]:.4f}', f'{m["hd95"]:.2f}'])
    add_body(doc, "表 4-4 内外部测试集各心脏解剖结构分割指标明细", indent=False)
    add_styled_table(doc, ["测试集", "解剖结构", "精准率", "召回率/敏感性", "Dice", "IoU", "HD95"], per_class_rows)

    add_figure(doc, figs["per_class"], "图 4-7 内外部测试集各心脏解剖结构 Dice 系数对比", width_in=5.6)
    add_figure(doc, figs["qualitative"], "图 4-8 内部与外部测试集典型病例分割可视化对比", width_in=6.0)

    add_heading(doc, "五、下一步研究方向")
    add_body(doc, "1. 3D 空间上下文与混合架构融合：探索 2.5D/3D Swin-Unet 或 CNN-Transformer 混合架构，结合边界感知损失函数，进一步提升心尖/心底切片及薄壁心肌（MYO）的分割精度。", indent=False)
    add_body(doc, "2. 多中心域泛化与测试时自适应：针对不同厂商 MRI 扫描仪的域偏移问题，引入频域增强、风格随机化或测试时自适应（TTA）策略，进一步提升跨中心泛化表现。", indent=False)
    add_body(doc, "3. 模型轻量化与临床心功能自动计算：通过知识蒸馏、剪枝与 TensorRT 量化降低显存与延迟开销，并集成 LVEF、EDV、ESV 自动测算模块以支持实时临床部署。", indent=False)

    add_heading(doc, "六、结论")
    add_body(doc, f"本研究基于 PyTorch 与 Swin-Unet 完成了 MICCAI 2020 M&Ms 心脏 MRI 多结构自动分割实验。经过 100 周期训练与形态学后处理优化，模型在内部独立测试集上取得了准确率 {in_post['accuracy']:.4f}、精准率 {in_post['precision']:.4f}、召回率/敏感性 {in_post['recall']:.4f}、Dice 系数 {in_post['dice']:.4f}、IoU {in_post['iou']:.4f} 与 HD95 {in_post['hd95']:.2f} 像素的优异性能；在外部多中心测试集上亦保持了 {out_post['dice']:.4f} 的高 Dice 系数与显著降低的边界误差，充分验证了 Swin-Unet 与形态学后处理在心脏 MRI 自动分割中的有效性与临床应用潜力。")

    doc.save(DOCX_PATH)
    print(f"Saved Word report to {DOCX_PATH} ({os.path.getsize(DOCX_PATH):,} bytes)")


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples_in = np.load(SAMPLES_IN_NPZ, allow_pickle=True)
    samples_out = np.load(SAMPLES_OUT_NPZ, allow_pickle=True)

    evals = data["epoch_eval"]
    figs = {
        "samples": plot_dataset_samples(samples_in),
        "loss": plot_training_loss(data),
        "acc": plot_metric_bar(evals, "accuracy", "准确率随训练周期的变化", "准确率", "fig3_accuracy.png"),
        "prec": plot_metric_bar(evals, "precision", "精准率随训练周期的变化", "精准率", "fig4_precision.png"),
        "rec": plot_metric_bar(evals, "recall", "召回率 / 敏感性随训练周期的变化", "召回率/敏感性", "fig5_recall.png"),
        "dice": plot_metric_bar(evals, "dice", "Dice 相似系数随训练周期的变化", "Dice 系数", "fig6_dice.png"),
        "hd95": plot_metric_bar(evals, "hd95", "95% 豪斯多夫距离 (HD95) 随训练周期的变化", "HD95 (像素)", "fig7_hd95.png", lower_is_better=True),
        "per_class": plot_per_class_comparison(data),
        "qualitative": plot_qualitative_results(samples_in, samples_out),
    }

    build_html_and_pdf(data, figs)
    build_docx(data, figs)


if __name__ == "__main__":
    main()
