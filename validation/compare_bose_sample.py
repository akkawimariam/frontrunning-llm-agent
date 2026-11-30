"""L4 extra evidence (23 Oct 2026), existing data only.

1. Bose check order in bose_agreement.py and the count of L4 cases that pass BOTH ordering conditions
   (R2a same block, R2c attacker gas strictly higher), independent of order, with how many of them are caught.
2. Cross-block cases that also have equal gas prices.
3. The 66 manually verified L4 cases (4- manual verification/manual_verification_sample - VERIFIED_v2.xlsx, sheet
   'NFT Buy Displacement', column 'Revised verdict (second review)'), split into strict / cross-block only /
   same-block equal gas only / both. Block and gas price are read from the case file (attacks_confirmed.json, matched
   by attacker + victim hash) and cross-checked against the sheet's own block / gas columns.
Runs with a Python that has openpyxl (thesis_env does not): the system Python 3.14.
usage: l4_bose_order_and_sample.py -> ../outputs/l4_bose_order_and_sample.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, collections
from pathlib import Path
from compare_bose import l4_case, T, SRC

OUT = __import__('paths').VALIDATION
SHEET = Path(__file__).resolve().parent / "manual_verification_results.csv"


def group(same_block, equal_gas, higher_gas):
    if same_block and higher_gas:
        return "strict_same_block_strictly_higher_gas"
    if not same_block and equal_gas:
        return "both_cross_block_and_equal_gas"
    if not same_block:
        return "cross_block_only"
    if equal_gas:
        return "same_block_equal_gas_only"
    return "same_block_attacker_gas_lower"


def main():
    l4 = json.load(open(T / SRC["L4"], encoding="utf-8")); rows = [l4_case(c) for c in l4]
    order = list(rows[0][0])
    both = [r for r in rows if r[0]["R2a_same_block"] and r[0]["R2c_attacker_strictly_higher_gas"]]
    xb = [r for r in rows if not r[0]["R2a_same_block"]]
    pop = collections.Counter(group(r[0]["R2a_same_block"], r[3]["gas_equal"], r[0]["R2c_attacker_strictly_higher_gas"]) for r in rows)

    import csv   # verification results as CSV (validation/manual_verification_results.csv), same columns as the sheet
    rows_csv = [r for r in csv.DictReader(open(SHEET, encoding="utf-8")) if r["label"] == "L4"]
    hdr = ["Sample ID", "Attacker Tx Hash", "Victim Tx Hash", "Attacker Block", "Victim Block", "Attacker GasPrice",
           "Victim GasPrice", "Revised verdict (second review)"]
    keys = ["sample_id", "attacker_tx", "victim_tx", "attacker_block", "victim_block", "attacker_gas_price",
            "victim_gas_price", "verdict"]
    col = {h: i for i, h in enumerate(hdr)}
    sample = [[int(r["sample_id"])] + [r[k] for k in keys[1:]] for r in rows_csv]
    by_pair = {(c["attacker_tx"]["hash"].lower(), c["victim_tx"]["hash"].lower()): (c, r) for c, r in zip(l4, rows)}
    out_rows, mismatch = [], 0
    for s in sample:
        key = (s[col["Attacker Tx Hash"]].lower(), s[col["Victim Tx Hash"]].lower()); c, r = by_pair[key]
        sb = int(s[col["Attacker Block"]]) == int(s[col["Victim Block"]])
        ag, vg = int(float(s[col["Attacker GasPrice"]])), int(float(s[col["Victim GasPrice"]]))
        g_case = group(r[0]["R2a_same_block"], r[3]["gas_equal"], r[0]["R2c_attacker_strictly_higher_gas"])
        g_sheet = group(sb, ag == vg, ag > vg); mismatch += g_case != g_sheet
        out_rows.append({"sample_id": s[0], "verdict": s[col["Revised verdict (second review)"]], "group": g_case,
                         "group_from_sheet_columns": g_sheet, "bose_category": r[2], "block_delta": r[3]["block_delta"]})
    res = {
        "bose_check_order": order,
        "token_id_same_contract_check_position": "R1_same_nft is checked FIRST (before R2a same block and R2c gas)",
        "pass_both_ordering_conditions": len(both),
        "of_which_caught": sum(r[2] == "caught" for r in both),
        "of_which_first_failure": dict(collections.Counter(r[1] or "none (caught)" for r in both)),
        "caught_share_pct": 100 * sum(r[2] == "caught" for r in both) / len(both),
        "cross_block": len(xb), "cross_block_also_equal_gas": sum(r[3]["gas_equal"] for r in xb),
        "cross_block_attacker_gas_strictly_higher": sum(r[0]["R2c_attacker_strictly_higher_gas"] for r in xb),
        "population_groups_2371": dict(pop),
        "sample_n": len(out_rows), "sample_verdicts": dict(collections.Counter(x["verdict"] for x in out_rows)),
        "sample_groups": dict(collections.Counter(x["group"] for x in out_rows)),
        "sample_group_mismatch_case_file_vs_sheet": mismatch, "sample_rows": out_rows,
        "sources": {"cases": SRC["L4"], "sample": "validation/manual_verification_results.csv"}}
    json.dump(res, open(OUT / "l4_bose_order_and_sample.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "sample_rows"}, indent=1))


if __name__ == "__main__":
    main()
