
from pathlib import Path

import pandas as pd


def validate_dataset(input_path: str) -> None:
    """Memvalidasi struktur dan kualitas dataset IMDb."""

    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    df = pd.read_csv(path)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Kolom dataset harus memuat: {required_columns}"
        )

    if df.empty:
        raise ValueError("Dataset kosong.")

    if df[["review", "sentiment"]].isnull().any().any():
        raise ValueError("Dataset memiliki nilai kosong.")

    valid_labels = {"positive", "negative"}
    actual_labels = set(df["sentiment"].str.lower().unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Label sentimen tidak valid: {actual_labels}"
        )

    if df["review"].astype(str).str.strip().eq("").any():
        raise ValueError("Terdapat ulasan kosong.")

    print("Validasi dataset berhasil.")
    print(f"Jumlah data: {len(df)}")
    print(f"Jumlah kolom: {len(df.columns)}")
    print("Distribusi sentimen:")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    validate_dataset("data/raw/IMDB Dataset.csv")
