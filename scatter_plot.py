"""Soru: Birbirine benzeyen iki özellik hangisi?"""
import matplotlib.pyplot as plt

from common import (COLORS, COURSES, HOUSE_COLUMN, HOUSES, dataset_argument,
                    load_training_set)
from stats import ft_mean

MARKERS = {"Gryffindor": "o", "Hufflepuff": "s", "Ravenclaw": "^",
           "Slytherin": "D"}


def correlation(xs, ys):
    """Pearson korelasyonu: -1 ile 1 arası. Eksik notu olan çiftler atlanır."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x == x and y == y]
    mean_x = ft_mean([x for x, _ in pairs])
    mean_y = ft_mean([y for _, y in pairs])
    product = square_x = square_y = 0.0
    for x, y in pairs:
        product += (x - mean_x) * (y - mean_y)
        square_x += (x - mean_x) ** 2
        square_y += (y - mean_y) ** 2
    return product / (square_x * square_y) ** 0.5


def rank_pairs(df):
    """Tüm ders çiftlerini korelasyonun büyüklüğüne göre sıralar."""
    scores = {course: df[course].tolist() for course in COURSES}
    pairs = []
    for i, first in enumerate(COURSES):
        for second in COURSES[i + 1:]:
            r = correlation(scores[first], scores[second])
            pairs.append((r, first, second))
    return sorted(pairs, key=lambda pair: abs(pair[0]), reverse=True)


def main():
    df = load_training_set(dataset_argument("scatter_plot.py"))
    pairs = rank_pairs(df)

    print("En güçlü 5 korelasyon:")
    for r, first, second in pairs[:5]:
        print(f"  {r:>7.4f}  {first} - {second}")
    r, first, second = pairs[0]
    print(f"\nCevap: en benzer iki özellik {first} ve {second}.")

    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    for house in HOUSES:
        students = df[df[HOUSE_COLUMN] == house]
        ax.scatter(students[first], students[second], s=36, alpha=0.7,
                   color=COLORS[house], marker=MARKERS[house],
                   edgecolors="white", linewidths=0.5, label=house)
    ax.set_xlabel(first)
    ax.set_ylabel(second)
    ax.set_title(f"En benzer iki özellik: {first} ve {second} (r = {r:.4f})")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Bina", frameon=False)
    plt.show()


if __name__ == "__main__":
    main()
