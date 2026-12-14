import re

import numpy as np

from minijev.data.text import patient_findings, patient_to_text

RAW_CODE = re.compile(r"\b[EV]_\d+|_@_")


def make_row(evidences):
    return {"AGE": 45, "SEX": "F", "INITIAL_EVIDENCE": "E_53", "EVIDENCES": str(evidences)}


def test_exact_rendering(evidences):
    row = make_row(["E_53", "E_56_@_4", "E_54_@_V_161", "E_54_@_V_112", "E_204_@_V_10", "E_130_@_V_11"])
    complaint, findings = patient_findings(row, evidences)
    assert complaint == f"{evidences['E_53']['question_en']} Yes."
    assert findings == [
        "How intense is the pain? 4/10.",
        "Characterize your pain: sensitive, haunting.",
        "Have you traveled out of the country in the last 4 weeks? No.",
    ]  # the 'NA' rash colour is left out


def test_every_value_has_text(evidences):
    for code, e in evidences.items():
        for value in e["possible-values"]:
            row = make_row(["E_53", f"{code}_@_{value}"])
            assert not RAW_CODE.search(patient_to_text(row, evidences, None))


def test_real_patients_have_no_raw_codes(evidences, subset):
    for pid, row in subset("val").iterrows():
        assert not RAW_CODE.search(patient_to_text(row, evidences, None, np.random.default_rng(pid)))


def test_budget_and_determinism(evidences, subset):
    for _, row in subset("val").head(100).iterrows():
        text = patient_to_text(row, evidences, 3, np.random.default_rng(1))
        assert text == patient_to_text(row, evidences, 3, np.random.default_rng(1))
        assert text.count("\n- ") == min(3, len(patient_findings(row, evidences)[1]))
