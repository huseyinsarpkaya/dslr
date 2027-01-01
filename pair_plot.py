"""Soru: Lojistik regresyonda hangi özellikleri kullanacaksın?

Köşegendeki histogramlar bir dersin binaları tek başına ayırıp ayırmadığını,
diğer kareler iki dersin birlikte nasıl davrandığını gösterir.
"""
import textwrap

import matplotlib.pyplot as plt

from common import (COLORS, COURSES, HOUSE_COLUMN, HOUSES, dataset_argument,
                    load_training_set)
from histogram import draw_histogram, scores_by_house


def main():
    df = load_training_set(dataset_argument("pair_plot.py"))
    students = {h: df[df[HOUSE_COLUMN] == h] for h in HOUSES}
    size = len(COURSES)

    print("Pair plot çiziliyor, birkaç saniye sürebilir...")
    fig, axes = plt.subplots(size, size, figsize=(20, 13))
    for row, y_course in enumerate(COURSES):
        for col, x_course in enumerate(COURSES):
            ax = axes[row][col]
            if row == col:
                draw_histogram(ax, scores_by_house(df, x_course))
            else:
                for house in HOUSES:
                    ax.plot(students[house][x_course],
                            students[house][y_course], linestyle="none",
                            marker=".", markersize=1.5, alpha=0.5,
                            color=COLORS[house])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_color("#c2c2c2")
            if row == size - 1:
                ax.set_xlabel(textwrap.fill(x_course, 16), fontsize=8)
            if col == 0:
                ax.set_ylabel(textwrap.fill(y_course, 16), fontsize=8,
                              rotation=0, ha="right", va="center")

    handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=8,
                          color=COLORS[h]) for h in HOUSES]
    fig.legend(handles, HOUSES, loc="upper center", ncols=len(HOUSES),
               bbox_to_anchor=(0.5, 0.965), frameon=False, fontsize=11)
    fig.suptitle("Ders çiftlerinin binalara göre dağılımı", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.925, bottom=0.06,
                        wspace=0.06, hspace=0.06)
    plt.show()


if __name__ == "__main__":
    main()
