
import re
from pathlib import Path

import pandas as pd


def clean_text(text: str) -> str:
    """Membersihkan teks ulasan IMDb."""

    text = str(text).lower()

    # Menghapus HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Menghapus URL
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Menghapus tanda baca dan karakter selain huruf/angka
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Merapikan spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(input_path: str, output_path: str) -> None:
    """Melakukan preprocessing pada dataset."""

    df = pd.read_csv(input_path)

    if "review" not in df.columns:
        raise ValueError("Kolom review tidak ditemukan.")

    df["review"] = df["review"].apply(clean_text)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    print(f"Preprocessing berhasil: {output}")
    print(f"Jumlah data: {len(df)}")
    print("\nContoh hasil preprocessing:")
    print(df["review"].iloc[0][:300])


if __name__ == "__main__":
    input_files = [
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/processed/test.csv",
        "data/processed/new_batch.csv"
    ]

    for input_file in input_files:
        output_file = input_file.replace(
            "data/processed/",
            "data/processed/cleaned_"
        )

        preprocess_dataset(input_file, output_file)
