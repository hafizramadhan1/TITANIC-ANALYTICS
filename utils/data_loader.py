"""Pemuatan dataset Titanic dengan path relatif (kompatibel Streamlit Cloud)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "train.csv")


def load_test() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "test.csv")


def load_gender_submission() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "gender_submission.csv")


def dataset_audit() -> dict:
    """Ringkasan audit tiga berkas dataset."""
    tr, te, gs = load_train(), load_test(), load_gender_submission()
    return {
        "train": {"baris": tr.shape[0], "kolom": tr.shape[1], "duplikat": int(tr.duplicated().sum()),
                  "missing": tr.isna().sum()[lambda s: s > 0].to_dict()},
        "test": {"baris": te.shape[0], "kolom": te.shape[1], "duplikat": int(te.duplicated().sum()),
                 "missing": te.isna().sum()[lambda s: s > 0].to_dict()},
        "gender_submission": {"baris": gs.shape[0], "kolom": gs.shape[1]},
    }
