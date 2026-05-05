from pathlib import Path

# Пути к папкам

PATH_ROOT = Path("D:/VSCodeProjects/GenshinVision")

PATH_AMBR = PATH_ROOT / "ambr"
PATH_CODE = PATH_ROOT / "code"
PATH_DATA = PATH_ROOT / "data"
PATH_FRAMES = PATH_ROOT / "frames"
PATH_MODELS = PATH_ROOT / "models"
PATH_TEST = PATH_ROOT / "test"
PATH_VIDEOS = PATH_ROOT / "videos"

PATH_AVATAR = PATH_AMBR / "avatar"
PATH_GACHA = PATH_AMBR / "gacha"

PATH_TEST_MENU = PATH_TEST / "characters_in_menu"
PATH_TEST_WORLD = PATH_TEST / "characters_in_world"
PATH_TEST_SKINS = PATH_TEST / "character_skins"

PATH_TEST_OOD_MENU = PATH_TEST / "ood_characters_in_menu"
PATH_TEST_OOD_WORLD = PATH_TEST / "ood_characters_in_world"
PATH_TEST_OOD_NON_CHARS = PATH_TEST / "ood_non_characters"

FOLDER_ORIGINAL = "original"
FOLDER_NEUTRAL = "neutral"
FOLDER_DEFAULT = "default"
FOLDER_ZOOMED = "zoomed"
FOLDER_FACE = "face"

# Файлы моделей

MODEL_EFFNET_B0_106 = "genshin_effnet_b0_106.pkl"

MODEL_EFFNET_B0_112_HEAD = "genshin_effnet_b0_112_head.pkl"
MODEL_EFFNET_B0_112_HEAD_EPOCH_3 = "genshin_effnet_b0_112_head_epoch_3.pkl"
MODEL_EFFNET_B0_112 = "genshin_effnet_b0_112.pkl"
MODEL_EFFNET_B0_112_EPOCH_0 = "genshin_effnet_b0_112_epoch_0.pkl"
MODEL_EFFNET_B0_112_NEW = "genshin_effnet_b0_112_new.pkl"
MODEL_EFFNET_B0_112_NEW_EPOCH_2 = "genshin_effnet_b0_112_new_epoch_2.pkl"

MODEL_EFFNET_B0_112_FT_HEAD_3 = "genshin_effnet_b0_112_ft_head_3.pkl"
MODEL_EFFNET_B0_112_FT_3_1 = "genshin_effnet_b0_112_ft_3_1.pkl"
MODEL_EFFNET_B0_112_FT_HEAD_5 = "genshin_effnet_b0_112_ft_head_5.pkl"
MODEL_EFFNET_B0_112_FT_5_1 = "genshin_effnet_b0_112_ft_5_1.pkl"
MODEL_EFFNET_B0_112_FT_5_5 = "genshin_effnet_b0_112_ft_5_5.pkl"
MODEL_EFFNET_B0_112_FT_HEAD_5_NEW = "genshin_effnet_b0_112_ft_head_5_new.pkl"
MODEL_EFFNET_B0_112_FT_5_1_NEW = "genshin_effnet_b0_112_ft_5_1_new.pkl"

# Заголовки столбцов

COLUMN_TRAIN_COUNT = "train_count"
COLUMN_VALID_COUNT = "valid_count"
COLUMN_TOTAL_COUNT = "total_count"
COLUMN_CHARACTER = "character"
COLUMN_IMAGE = "image"
COLUMN_PRED = "pred"
COLUMN_PROB = "prob"
COLUMN_MIN_PROB = "min_prob"
COLUMN_STATUS = "status"

COLUMN_CHARACTER_RU = "Персонаж"
COLUMN_PROB_RU = "Вероятность"

# Тёмная тема

THEME_LIGHT = "light"
THEME_DARK = "dark"
COLOR_THEME_DARK_BG = "#121314"
COLOR_THEME_DARK_TEXT = "#ffffff"
COLOR_THEME_DARK_EDGE = "#ffffff"
