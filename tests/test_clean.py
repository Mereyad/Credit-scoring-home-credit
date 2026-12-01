import numpy as np
import pandas as pd

from src.clean import clean


def test_clean_rules():
    df = pd.DataFrame({
        "age": [0, 45], "revolving_utilization": [0.5, 5000.0],
        "late_30_59": [98, 1], "late_60_89": [98, 0], "late_90": [98, 2],
    })
    out = clean(df)
    assert out["late_code_flag"].tolist() == [1, 0]
    assert out.loc[0, ["late_30_59", "late_60_89", "late_90"]].isna().all()
    assert out.loc[1, "late_90"] == 2
    assert np.isnan(out.loc[0, "age"]) and out.loc[1, "age"] == 45
    assert np.isnan(out.loc[1, "revolving_utilization"])
    assert df.loc[0, "age"] == 0  # input is not modified
