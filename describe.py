"""Bir veri setindeki sayısal özelliklerin özet istatistiklerini gösterir."""
import shutil
import sys

import pandas as pd

from common import load_dataset
from stats import (clean, ft_count, ft_max, ft_mean, ft_min, ft_percentile,
                   ft_std)

ROWS = [
    ("Count", ft_count),
    ("Mean", ft_mean),
    ("Std", ft_std),
    ("Min", ft_min),
    ("25%", lambda v: ft_percentile(v, 0.25)),
    ("50%", lambda v: ft_percentile(v, 0.50)),
    ("75%", lambda v: ft_percentile(v, 0.75)),
    ("Max", ft_max),
]
LABEL_WIDTH = 6


def numeric_features(df):
    """Sayısal sütunları {ad: değerler} olarak döndürür.

    Index yalnızca satır numarası olduğu için, tamamen boş sütunlar da
    (ör. test setindeki Hogwarts House) hesaplanacak değer olmadığı için atlanır.
    """
    features = {}
    for name in df.columns:
        if name == "Index" or not pd.api.types.is_numeric_dtype(df[name]):
            continue
        values = clean(df[name])
        if values:
            features[name] = values
    return features


def build_columns(features):
    """Her özellik için [başlık, count, mean, ...] metin listesi üretir."""
    columns = []
    for name, values in features.items():
        cells = [name] + [f"{func(values):.6f}" for _, func in ROWS]
        width = ft_max([len(cell) for cell in cells])
        columns.append([cell.rjust(width + 2) for cell in cells])
    return columns


def print_table(columns):
    """Tabloyu yazdırır, terminale sığmayan sütunları alt bloğa geçirir."""
    labels = [""] + [label for label, _ in ROWS]
    terminal_width = shutil.get_terminal_size((120, 24)).columns
    start = 0
    while start < len(columns):
        end = start
        used = LABEL_WIDTH
        while end < len(columns) and (
                end == start or used + len(columns[end][0]) <= terminal_width):
            used += len(columns[end][0])
            end += 1
        if start > 0:
            print()
        for i, label in enumerate(labels):
            print(label.ljust(LABEL_WIDTH)
                  + "".join(col[i] for col in columns[start:end]))
        start = end


def main():
    if len(sys.argv) != 2:
        sys.exit("Kullanım: python describe.py <dataset.csv>")
    features = numeric_features(load_dataset(sys.argv[1]))
    if not features:
        sys.exit("Hata: dosyada sayısal özellik bulunamadı.")
    print_table(build_columns(features))


if __name__ == "__main__":
    main()
