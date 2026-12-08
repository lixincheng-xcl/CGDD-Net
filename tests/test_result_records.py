from decimal import Decimal
from scripts.validate_results import validate, read_csv


def test_all_recorded_results_and_derived_reports():
    report, derived = validate()
    assert report['status'] == 'passed'
    assert [r['F1_delta_pp'] for r in derived['guidance_contrast.csv']] == ['0.43', '1.11', '0.61', '0.51']
    assert len(derived['operating_points.csv']) == 52


def test_other_task_scores_are_retained_without_ranking_override():
    rows = read_csv('paper_other_tasks.csv')
    ranked = sorted(rows, key=lambda r: Decimal(r['CVC-ClinicDB_mDice']), reverse=True)
    assert [r['method'] for r in ranked[:2]] == ['DA-TransUNet', 'TransUNet']
    ours = next(r for r in rows if r['method'] == 'CGDD-Net')
    assert ours['CVC-ClinicDB_mDice'] == '0.8409'


def test_transfer_case_ranking_is_not_uniformly_best():
    rows = read_csv('paper_transfer_cases.csv')
    cases = {}
    for r in rows:
        cases.setdefault((r['source'], r['target']), []).append(r)
    wins = sum(max(v, key=lambda r: Decimal(r['iou']))['model'] == 'CGDD-Net' for v in cases.values())
    assert wins == 8
