import pandas as pd
import seaborn as sns
from fastai.vision.all import *
from math import ceil
from matplotlib.gridspec import GridSpec

from constants import *

sns.set_theme()


def show_boxplot_themed(x, title="", xlabel="", theme=THEME_DARK):
    sns.boxplot(x=x).set(title=title, xlabel=xlabel)

    if theme == THEME_DARK:
        fig = plt.gcf()
        fig.set_facecolor(COLOR_THEME_DARK_BG)

        ax = plt.gca()
        ax.tick_params(colors=COLOR_THEME_DARK_TEXT)
        ax.xaxis.label.set_color(COLOR_THEME_DARK_TEXT)
        ax.yaxis.label.set_color(COLOR_THEME_DARK_TEXT)
        ax.title.set_color(COLOR_THEME_DARK_TEXT)


def predict_from_image(image_path, learn, show_plot=False, theme=THEME_DARK):
    image = PILImage.create(image_path)

    with learn.no_bar():
        pred, pred_index, probs = learn.predict(image)
    prob = probs[pred_index].item()

    if show_plot:
        print(f"Изображение: {"\u200b" + str(image_path)}")
        print(f"Персонаж: {pred}")
        print(f"Вероятность: {prob}")

        plt.figure(figsize=(10, 5))
        plt.axis("off")
        plt.imshow(image)

        if theme == THEME_DARK:
            plt.gcf().set_facecolor(color=COLOR_THEME_DARK_BG)
        
    else:
        return pd.Series({
            COLUMN_IMAGE: image_path.stem,
            COLUMN_PRED: pred,
            COLUMN_PROB: f"{prob:.4f}"
        })


def predict_from_folder(folder_path, learn, sort_by_prob=True):
    preds = []
    for image_path in folder_path.rglob("*.png"):
        preds.append(predict_from_image(image_path, learn))

    result = pd.DataFrame(preds)
    result[["character", "number"]] = result[COLUMN_IMAGE].str.rsplit(" ", n=1, expand=True)
    result["number"] = result["number"].astype(int)

    result = result.sort_values(["character", "number"]) \
        .drop(columns=["character", "number"]) \
        .reset_index(drop=True)

    if sort_by_prob:
        return result.sort_values([COLUMN_PROB, COLUMN_PRED]).reset_index(drop=True)

    return result


def predict_from_folder_with_agg(folder_path, learn, sort_by_prob=True):
    results = []
    for folder_path in folder_path.iterdir():
        preds = predict_from_folder(folder_path, learn)

        actual, _ = preds.at[0, COLUMN_IMAGE].rsplit(" ", maxsplit=1)
        status = "Ошибка"
        for pred in preds[COLUMN_PRED]:
            if pred != actual:
                break
        else:
            status = "ОК"

        result = pd.Series({
            COLUMN_CHARACTER: actual,
            COLUMN_STATUS: status,
            COLUMN_MIN_PROB: preds[COLUMN_PROB].astype(float).min()
        })

        results.append(result)
    
    if sort_by_prob:
        return pd.DataFrame(results) \
            .sort_values([COLUMN_STATUS, COLUMN_MIN_PROB, COLUMN_CHARACTER]) \
            .reset_index(drop=True)
    
    return pd.DataFrame(results)


def get_top_preds_from_image(image_path, learn, n_preds=5, show_plot=False, theme=THEME_DARK):
    image = PILImage.create(image_path)

    with learn.no_bar():
        _, _, probs = learn.predict(image)
    probs, probs_index = probs.sort(descending=True)

    top_classes = [learn.dls.vocab[i] for i in probs_index[:n_preds]]
    top_probs = [f"{prob.item():.4f}" for prob in probs[:n_preds]]

    result = pd.DataFrame({
        COLUMN_CHARACTER_RU: top_classes,
        COLUMN_PROB_RU: top_probs
    })

    if show_plot:
        fig = plt.figure(figsize=(15, 5))
        gs = GridSpec(nrows=1, ncols=2, figure=fig, width_ratios=[3, 1], wspace=0, hspace=0)

        ax_image = fig.add_subplot(gs[0])
        ax_image.axis("off")
        ax_image.imshow(PILImage.create(image_path), aspect="equal")
        
        ax_table = fig.add_subplot(gs[1])
        ax_table.axis("off")

        table = ax_table.table(
            cellText=result.values, colLabels=result.columns,
            cellLoc="center", loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(14)
        table.scale(1, 2.5)

        if theme == THEME_DARK:
            fig.set_facecolor(color=COLOR_THEME_DARK_BG)

            ax_image.set_facecolor(color=COLOR_THEME_DARK_BG)
            ax_table.set_facecolor(color=COLOR_THEME_DARK_BG)

            for _, cell in table.get_celld().items():
                cell.set_facecolor(color=COLOR_THEME_DARK_BG)
                cell.set_text_props(color=COLOR_THEME_DARK_TEXT)
                cell.set_edgecolor(color=COLOR_THEME_DARK_EDGE)
    
    else:
        return result


def show_top_characters_from_preds(preds, n_characters=5, n_images_in_row=5, theme=THEME_DARK):
    preds[COLUMN_PROB_RU] = preds[COLUMN_PROB_RU].astype(float)
    preds = preds[preds[COLUMN_PROB_RU] >= 0.01]

    top_characters = preds.groupby(COLUMN_CHARACTER_RU)[COLUMN_PROB_RU].sum().reset_index()
    top_characters = top_characters.sort_values(COLUMN_PROB_RU, ascending=False).head(n_characters)

    n_rows = ceil(n_characters / n_images_in_row)
    fig = plt.figure(figsize=(15, n_rows * 3))
    gs = GridSpec(nrows=n_rows, ncols=5, figure=fig, wspace=0.1, hspace=0.1)

    if theme == THEME_DARK:
        fig.set_facecolor(color=COLOR_THEME_DARK_BG)
    
    for i, character in zip(
        range(top_characters.shape[0]),
        top_characters[COLUMN_CHARACTER_RU]
    ):
        character_images_path = PATH_DATA / character / FOLDER_ORIGINAL / FOLDER_DEFAULT
        image_paths = [path for path in character_images_path.iterdir()]

        ax = fig.add_subplot(gs[i // n_images_in_row, i % n_images_in_row])
        ax.axis("off")
        ax.imshow(PILImage.create(image_paths[0]))


def show_top_preds_from_folder(
        folder_path, learn, n_preds=5,
        n_characters=5, n_images_in_row=5, theme=THEME_DARK
):
    image_paths = [image_path for image_path in folder_path.rglob("*.png")]
    n_images = len(image_paths)

    fig = plt.figure(figsize=(15, n_images * 5))
    gs = GridSpec(
        nrows=n_images, ncols=2, figure=fig,
        width_ratios=[3, 1], wspace=0, hspace=0.1
    )

    if theme == THEME_DARK:
        fig.set_facecolor(color=COLOR_THEME_DARK_BG)
    
    all_top_preds = []
    for i, image_path in enumerate(image_paths):
        ax_image = fig.add_subplot(gs[i, 0])
        ax_image.imshow(PILImage.create(image_path), aspect="equal")
        ax_image.axis("off")
        
        ax_table = fig.add_subplot(gs[i, 1])
        ax_table.axis("off")
        
        top_preds = get_top_preds_from_image(image_path, learn, n_preds)
        all_top_preds.append(top_preds)

        table = ax_table.table(
            cellText=top_preds.values, colLabels=top_preds.columns,
            cellLoc="center", loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(14)
        table.scale(1, 2.5)

        if theme == THEME_DARK:
            ax_table.set_facecolor(color=COLOR_THEME_DARK_BG)
            for _, cell in table.get_celld().items():
                cell.set_facecolor(color=COLOR_THEME_DARK_BG)
                cell.set_text_props(color=COLOR_THEME_DARK_TEXT)
                cell.set_edgecolor(color=COLOR_THEME_DARK_EDGE)
    
    preds = pd.concat(all_top_preds).reset_index(drop=True)

    show_top_characters_from_preds(
        preds, n_characters=n_characters, n_images_in_row=n_images_in_row, theme=theme
    )


def get_top_preds_from_image_multi(image_path, learns, col_labels, n_preds=5):
    results = {}
    for learn, col_name in zip(learns, col_labels):
        with learn.no_bar():
            _, _, probs = learn.predict(PILImage.create(image_path))
        probs, probs_index = probs.sort(descending=True)

        top_classes = [learn.dls.vocab[i] for i in probs_index[:n_preds]]
        top_probs = [f"{prob.item():.2f}" for prob in probs[:n_preds]]

        results[col_name] = [f"{character} ({prob})" for character, prob in zip(top_classes, top_probs)]

    return pd.DataFrame(results).T


def show_top_characters_from_preds_multi(preds, n_characters=6, n_images_in_row=6, theme=THEME_DARK):
    records = []
    for col in preds.columns:
        for cell in preds[col]:
            parts = cell.rsplit(" ", maxsplit=1)
            records.append((parts[0], float(parts[1][1:-1])))

    preds = pd.DataFrame(records, columns=[COLUMN_CHARACTER_RU, COLUMN_PROB_RU])

    preds[COLUMN_PROB_RU] = preds[COLUMN_PROB_RU].astype(float)
    preds = preds[preds[COLUMN_PROB_RU] >= 0.01]

    top_characters = preds.groupby(COLUMN_CHARACTER_RU)[COLUMN_PROB_RU].sum().reset_index()
    top_characters = top_characters.sort_values(COLUMN_PROB_RU, ascending=False).head(n_characters)

    n_rows = ceil(n_characters / n_images_in_row)
    fig = plt.figure(figsize=(22, n_rows * 3))
    gs = GridSpec(nrows=n_rows, ncols=n_images_in_row, figure=fig, wspace=0.1, hspace=0.1)

    if theme == THEME_DARK:
        fig.set_facecolor(color=COLOR_THEME_DARK_BG)
    
    for i, character in zip(
        range(top_characters.shape[0]),
        top_characters[COLUMN_CHARACTER_RU]
    ):
        character_images_path = PATH_DATA / character / FOLDER_ORIGINAL / FOLDER_DEFAULT
        image_paths = [path for path in character_images_path.iterdir()]

        ax = fig.add_subplot(gs[i // n_images_in_row, i % n_images_in_row])
        ax.axis("off")
        ax.imshow(PILImage.create(image_paths[0]))


def show_top_preds_from_folder_multi(
        folder_path, learns, col_labels, n_preds=5,
        n_characters=6, n_images_in_row=6, theme=THEME_DARK
):
    image_paths = [image_path for image_path in folder_path.rglob("*.png")]
    n_images = len(image_paths)
    
    fig = plt.figure(figsize=(22, n_images * 5))
    gs = GridSpec(nrows=n_images, ncols=2, figure=fig, width_ratios=[1, 1], wspace=0.1, hspace=0.1)
    
    if theme == THEME_DARK:
        fig.set_facecolor(color=COLOR_THEME_DARK_BG)
    
    all_top_preds = []
    for i, image_path in enumerate(image_paths):
        ax_image = fig.add_subplot(gs[i, 0])
        ax_image.imshow(PILImage.create(image_path), aspect="equal")
        ax_image.axis("off")
        
        ax_table = fig.add_subplot(gs[i, 1])
        ax_table.axis("off")
        
        top_preds = get_top_preds_from_image_multi(image_path, learns, col_labels, n_preds)
        all_top_preds.append(top_preds)
        
        table = ax_table.table(
            cellText=top_preds.values, rowLabels=top_preds.index,
            colLabels=None, cellLoc="center", loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2.0)
        
        if theme == THEME_DARK:
            ax_table.set_facecolor(color=COLOR_THEME_DARK_BG)
            for _, cell in table.get_celld().items():
                cell.set_facecolor(color=COLOR_THEME_DARK_BG)
                cell.set_text_props(color=COLOR_THEME_DARK_TEXT)
                cell.set_edgecolor(color=COLOR_THEME_DARK_EDGE)
    
    preds = pd.concat(all_top_preds).reset_index(drop=True)

    show_top_characters_from_preds_multi(
        preds, n_characters=n_characters, n_images_in_row=n_images_in_row, theme=theme
    )
