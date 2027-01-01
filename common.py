"""Programların ortak kullandığı sabitler ve veri okuma yardımcıları."""
import sys

import pandas as pd

DEFAULT_DATASET = "datasets/dataset_train.csv"
HOUSE_COLUMN = "Hogwarts House"
HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
COLORS = {
    "Gryffindor": "#c62828",
    "Hufflepuff": "#e0a100",
    "Ravenclaw": "#2a78d6",
    "Slytherin": "#1baf7a",
}
COURSES = [
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms",
    "Flying",
]


def load_dataset(path, columns=()):
    """CSV'yi okur ve istenen sütunların bulunduğunu kontrol eder."""
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError) as error:
        sys.exit(f"Hata: dosya okunamadı: {error}")
    if len(df) == 0:
        sys.exit("Hata: dosyada hiç öğrenci yok.")
    # Sonsuz değerler hesapları bozar, bu yüzden eksik not sayılır.
    df = df.replace([float("inf"), float("-inf")], float("nan"))
    for name in columns:
        if name not in df.columns:
            sys.exit(f"Hata: '{name}' sütunu dosyada yok.")
        if name in COURSES and not pd.api.types.is_numeric_dtype(df[name]):
            sys.exit(f"Hata: '{name}' sütunu sayısal değil.")
    return df


def load_training_set(path):
    """Binası bilinen öğrencileri döndürür.

    Her binanın her derste en az iki farklı notu olmalıdır. Aksi halde
    ortalama veya standart sapma hesaplanırken sıfıra bölme oluşur.
    """
    df = load_dataset(path, [HOUSE_COLUMN] + COURSES)
    df = df[df[HOUSE_COLUMN].isin(HOUSES)].reset_index(drop=True)
    for house in HOUSES:
        if not (df[HOUSE_COLUMN] == house).any():
            sys.exit(f"Hata: dosyada {house} öğrencisi yok. "
                     "Eğitim veri setini kullan.")
        for course in COURSES:
            if df.loc[df[HOUSE_COLUMN] == house, course].nunique() < 2:
                sys.exit(f"Hata: '{course}' dersinde {house} için en az iki "
                         "farklı not gerekli.")
    return df


def dataset_argument(program):
    """Grafik programları için isteğe bağlı dosya yolu argümanını okur."""
    if len(sys.argv) > 2:
        sys.exit(f"Kullanım: python {program} [dataset_train.csv]")
    return sys.argv[1] if len(sys.argv) == 2 else DEFAULT_DATASET
