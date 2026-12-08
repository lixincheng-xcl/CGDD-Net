"""Validate reported CSVs and generate nonduplicated derived result tables."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = Decimal
DATASETS = ("DRIVE", "CHASE_DB1", "STARE", "HRF")


def read_csv(name, root=ROOT):
    with (root / "results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(root=ROOT):
    main = read_csv("paper_results.csv", root)
    require(len(main) == 4, "Expected four in-domain results")
    by_dataset = {r["dataset"]: r for r in main}
    require(set(by_dataset) == set(DATASETS), "In-domain datasets differ")
    ablation = read_csv("paper_ablation.csv", root)
    require(len(ablation) == 28, "Expected seven ablations per dataset")
    indexed = {(r["dataset"], r["configuration"]): r for r in ablation}
    require(len(indexed) == 28, "Duplicate ablation rows")
    for dataset in DATASETS:
        for metric in ("SE", "SP", "ACC", "F1", "AUC", "mIoU", "HD95_mean", "HD95_sd"):
            require(D(indexed[dataset, "full"][metric]) == D(by_dataset[dataset][metric]),
                    f"Full-model mismatch: {dataset}/{metric}")
    transfer = read_csv("paper_transfer.csv", root)
    require(len(transfer) == 12 and len({(r['source'], r['target']) for r in transfer}) == 12,
            "Expected twelve unique source/target directions")
    for row in transfer:
        require(row["source"] != row["target"], "Transfer includes an in-domain row")
        for metric in ("SE", "SP", "ACC", "F1", "AUC"):
            delta = D(row[metric]) - 100 * D(by_dataset[row["target"]][metric])
            require(delta == D(row[metric + "_delta_pp"]), f"Transfer delta mismatch: {row}")
    curves = read_csv("paper_curve_areas.csv", root)
    require(len(curves) == 32 and len({(r['dataset'], r['method']) for r in curves}) == 32,
            "Expected 32 unique curve rows")
    for row in curves:
        for metric in ("roc_auc_legend", "auprc_legend"):
            require(0 <= D(row[metric]) <= 1, f"Curve area out of range: {row}")
        if row["method"] == "CGDD-Net":
            require(D(row['roc_auc_legend']) == D(by_dataset[row['dataset']]['AUC']),
                    "CGDD-Net curve/table AUC mismatch")
    cases = read_csv("paper_transfer_cases.csv", root)
    require(len(cases) == 60 and len({(r['source'], r['target'], r['model']) for r in cases}) == 60,
            "Expected 60 unique transfer cases")
    for row in cases:
        require(0 <= D(row['iou']) <= 1, "Case IoU out of range")
    other = read_csv("paper_other_tasks.csv", root)
    require(len(other) == 5, "Expected five methods in other-task table")
    for row in other:
        for key, value in row.items():
            if key != 'method':
                require(0 <= D(value) <= 1, f"Other-task score out of range: {row}")
    comparisons = read_csv("paper_comparisons.csv", root)
    points = [dict(dataset=r['dataset'], method=r['method'], SE=r['SE'], SP=r['SP'],
                   FPR=f"{1-D(r['SP']):.4f}", TPR=r['SE'])
              for r in comparisons if r['SE'] and r['SP']]
    require(len(points) == 52, "Expected 52 reported operating points")
    guidance, gains = [], []
    for dataset in DATASETS:
        one, three = indexed[dataset, 'dcdf'], indexed[dataset, 'detail_decoder']
        guidance.append(dict(dataset=dataset, single_stage_F1=one['F1'], three_stage_F1=three['F1'],
                             F1_delta_pp=f"{100*(D(three['F1'])-D(one['F1'])):.2f}"))
        gains.append(dict(dataset=dataset, **{m+'_delta_pp': f"{100*(D(by_dataset[dataset][m])-D(indexed[dataset,'baseline'][m])):.2f}"
                                             for m in ('SE', 'ACC', 'F1', 'AUC')}))
    return {'status': 'passed', 'in_domain_rows': 4, 'ablation_rows': 28,
            'transfer_directions': 12, 'curve_values': 64, 'transfer_case_values': 60,
            'other_task_values': 30, 'operating_points': 52}, {
                'operating_points.csv': points, 'guidance_contrast.csv': guidance,
                'ablation_gains.csv': gains}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, help='Optional directory for derived CSVs')
    args = p.parse_args(argv)
    summary, tables = validate()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            with (args.output_dir / name).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
