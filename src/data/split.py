
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    input_path: str,
    output_dir: str,
    random_state: int = 42
) -> None:
    """Membagi dataset menjadi train, validation, test, dan new batch."""

    df = pd.read_csv(input_path)

    # Memisahkan 20% data untuk simulasi data baru
    main_data, new_batch = train_test_split(
        df,
        test_size=0.20,
        random_state=random_state,
        stratify=df["sentiment"]
    )

    # Membagi 80% data sisanya menjadi 70% train,
    # 10% validation, dan 20% test dari total data utama.
    train_data, temp_data = train_test_split(
        main_data,
        test_size=0.30,
        random_state=random_state,
        stratify=main_data["sentiment"]
    )

    val_data, test_data = train_test_split(
        temp_data,
        test_size=2/3,
        random_state=random_state,
        stratify=temp_data["sentiment"]
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(output_path / "train.csv", index=False)
    val_data.to_csv(output_path / "val.csv", index=False)
    test_data.to_csv(output_path / "test.csv", index=False)
    new_batch.to_csv(output_path / "new_batch.csv", index=False)

    print("Pembagian dataset berhasil.")
    print(f"Train      : {len(train_data)} data")
    print(f"Validation : {len(val_data)} data")
    print(f"Test       : {len(test_data)} data")
    print(f"New batch  : {len(new_batch)} data")


if __name__ == "__main__":
    split_dataset(
        input_path="data/raw/IMDB Dataset.csv",
        output_dir="data/processed",
        random_state=42
    )
