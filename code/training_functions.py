import seaborn as sns
from fastai.vision.all import *

from constants import *

sns.set_theme()


def get_dls_train_valid_counts(dls):
    train_valid_counts = []

    train_labels = [dls.train_ds[i][1].item() for i in range(len(dls.train_ds))]
    train_counts = {}
    for label in train_labels:
        train_counts[label] = train_counts.get(label, 0) + 1

    valid_labels = [dls.valid_ds[i][1].item() for i in range(len(dls.valid_ds))]
    valid_counts = {}
    for label in valid_labels:
        valid_counts[label] = valid_counts.get(label, 0) + 1

    labels = dls.vocab
    for i in range(len(labels)):
        train_valid_counts.append(
            pd.Series({
                COLUMN_CHARACTER: labels[i],
                COLUMN_TRAIN_COUNT: train_counts[i],
                COLUMN_VALID_COUNT: valid_counts[i],
                COLUMN_TOTAL_COUNT: train_counts[i] + valid_counts[i]
            })
        )
    
    return pd.DataFrame(train_valid_counts) \
        .sort_values([COLUMN_TOTAL_COUNT, COLUMN_CHARACTER]) \
        .reset_index(drop=True)


def show_batch_themed(dls, max_n=16, theme=THEME_DARK):
    dls.show_batch(max_n=max_n)

    if theme == THEME_DARK:
        fig = plt.gcf()
        fig.set_facecolor(COLOR_THEME_DARK_BG)

        for ax in fig.axes:
            ax.title.set_color(COLOR_THEME_DARK_TEXT)

def get_best_lr(learn, theme=THEME_DARK):
    best_lr = learn.lr_find().valley

    ax = plt.gca()
    ax.set_xlabel("Скорость обучения (learning rate)")
    ax.set_ylabel("Потери (loss)")
    ax.set_title("Зависимость потерь от скорости обучения")

    if theme == THEME_DARK:
        fig = plt.gcf()
        fig.set_facecolor(COLOR_THEME_DARK_BG)

        ax.tick_params(colors=COLOR_THEME_DARK_TEXT)
        ax.xaxis.label.set_color(COLOR_THEME_DARK_TEXT)
        ax.yaxis.label.set_color(COLOR_THEME_DARK_TEXT)
        ax.title.set_color(COLOR_THEME_DARK_TEXT)
    
    return best_lr
