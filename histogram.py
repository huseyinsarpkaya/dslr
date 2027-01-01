"""Soru: Hangi dersin not dağılımı dört binada da homojen?"""
import matplotlib.pyplot as plt

from common import (COLORS, COURSES, HOUSE_COLUMN, HOUSES, dataset_argument,
                    load_training_set)
from stats import clean, ft_count, ft_max, ft_mean, ft_min

BINS = 25


def scores_by_house(df, course):
    return {house: clean(df.loc[df[HOUSE_COLUMN] == house, course])
            for house in HOUSES}


def separation(groups):
    """Binalar arası farkın bina içi yayılıma oranı (F oranı).

    Küçük değer: binaların notları birbirine benziyor, dağılım homojen.
    Büyük değer: ders binaları birbirinden ayırıyor.
    """
    everyone = [v for values in groups.values() for v in values]
    overall_mean = ft_mean(everyone)
    between = 0.0
    within = 0.0
    for values in groups.values():
        house_mean = ft_mean(values)
        between += ft_count(values) * (house_mean - overall_mean) ** 2
        for v in values:
            within += (v - house_mean) ** 2
    between /= len(groups) - 1
    within /= ft_count(everyone) - len(groups)
    return between / within


def draw_histogram(ax, groups):
    """Dört binayı aynı aralıklarla çizer.

    Binaların öğrenci sayısı farklı olduğu için sayı yerine yoğunluk çizilir.
    Böylece her binanın toplam alanı 1 olur ve şekiller karşılaştırılabilir.
    """
    everyone = [v for values in groups.values() for v in values]
    low, high = ft_min(everyone), ft_max(everyone)
    edges = [low + (high - low) * i / BINS for i in range(BINS + 1)]
    for house, values in groups.items():
        ax.hist(values, bins=edges, density=True, histtype="stepfilled",
                facecolor=(COLORS[house], 0.3), edgecolor=COLORS[house],
                linewidth=1.5)


def main():
    df = load_training_set(dataset_argument("histogram.py"))
    groups = {course: scores_by_house(df, course) for course in COURSES}
    scores = {course: separation(groups[course]) for course in COURSES}
    ranking = sorted(COURSES, key=scores.get)

    print("Binalar arası ayrışma (küçük = homojen):")
    for course in ranking:
        print(f"  {course:<30} {scores[course]:>10.2f}")
    print(f"\nCevap: en homojen ders {ranking[0]}.")

    fig, axes = plt.subplots(3, 5, figsize=(17, 9), layout="constrained")
    panels = list(axes.flat)
    for ax, course in zip(panels, ranking):
        draw_histogram(ax, groups[course])
        ax.set_title(course, fontsize=10,
                     fontweight="bold" if course == ranking[0] else "normal")
        ax.set_xlabel("Not", fontsize=8)
        ax.set_ylabel("Yoğunluk", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in panels[len(ranking):]:
        ax.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[h]) for h in HOUSES]
    panels[-1].legend(handles, HOUSES, title="Bina", loc="center",
                      frameon=False, fontsize=11)
    fig.suptitle(f"Binalara göre not dağılımları, en homojenden başlayarak "
                 f"(en homojen: {ranking[0]})")
    plt.show()


if __name__ == "__main__":
    main()
