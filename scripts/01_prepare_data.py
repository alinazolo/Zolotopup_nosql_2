import os
import json
from pathlib import Path

import kagglehub
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

DATASET_NAME = "Cornell-University/arxiv/versions/316"
DATASET_FILENAME = "arxiv-metadata-oai-snapshot.json"

INPUT_FILE = DATA_DIR / DATASET_FILENAME
OUTPUT_FILE = DATA_DIR / "arxiv_subset.parquet"

MAX_RECORDS = 10_000

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Шлях до вже завантаженого датасету в кеші KaggleHub
CACHE_FILE = (
    Path.home()
    / ".cache"
    / "kagglehub"
    / "datasets"
    / "Cornell-University"
    / "arxiv"
    / "versions"
    / "316"
    / DATASET_FILENAME
)

# Завантажуємо змінні середовища
load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. Download dataset
# --------------------------------------------------


def download_dataset() -> Path:
    """
    Перевіряємо наявність датасету:
    1. У локальній директорії data/.
    2. У кеші KaggleHub.
    3. Якщо файл відсутній — завантажуємо версію 316.
    """

    # Перевіряємо локальний файл
    if INPUT_FILE.is_file() and INPUT_FILE.stat().st_size > 0:
        print(f"Локальний датасет знайдено: {INPUT_FILE}")
        return INPUT_FILE

    # Перевіряємо кеш KaggleHub
    if CACHE_FILE.is_file() and CACHE_FILE.stat().st_size > 0:
        print(f"Датасет знайдено в кеші: {CACHE_FILE}")
        return CACHE_FILE

    # Налаштовуємо авторизацію Kaggle
    api_token = os.getenv("KAGGLE_API")

    if not api_token:
        raise ValueError("KAGGLE_API is missing in .env")

    os.environ["KAGGLE_API_TOKEN"] = api_token

    print("Завантажуємо датасет з Kaggle...")
    print(f"Версія датасету: {DATASET_NAME}")

    dataset_path = Path(kagglehub.dataset_download(DATASET_NAME))

    input_file = dataset_path / DATASET_FILENAME

    if not input_file.is_file():
        raise FileNotFoundError(f"Файл датасету не знайдено: {input_file}")

    if input_file.stat().st_size == 0:
        raise ValueError(f"Файл датасету порожній: {input_file}")

    print(f"Датасет завантажено: {input_file}")

    return input_file


# --------------------------------------------------
# 3. Extract publication year
# --------------------------------------------------


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті —
    це рік першої публікації на arXiv.

    update_date — дата останнього оновлення,
    яка може бути на роки пізніше.
    """

    try:
        versions = paper.get("versions", [])

        if versions:
            created = versions[0]["created"]

            # Формат: "Mon, 2 Apr 2007 19:18:42 GMT"
            return int(created.split()[3])

    except (IndexError, ValueError, KeyError, TypeError):
        pass

    # Запасний варіант: update_date
    try:
        return int(paper.get("update_date", "")[:4])

    except (ValueError, TypeError):
        return 2000


# --------------------------------------------------
# 4. Format authors
# --------------------------------------------------


def format_authors(paper: dict) -> str:
    """
    Перетворюємо структурований список authors_parsed
    у читабельний рядок.

    Обмеження: не більше 10 авторів.
    """

    parsed = paper.get("authors_parsed", [])

    if parsed:
        parts = []

        for entry in parsed[:10]:
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""

            if last:
                parts.append(f"{last} {first}".strip())

        if parts:
            return ", ".join(parts)

    # Запасний варіант: сирий рядок authors
    return (paper.get("authors") or "").replace("\n", " ")


# --------------------------------------------------
# 5. Read and prepare dataset
# --------------------------------------------------


def prepare_data(input_file: Path) -> pd.DataFrame:
    """
    Читаємо JSONL-файл рядок за рядком,
    очищуємо дані та формуємо вибірку статей.
    """

    records = []
    seen_ids = set()

    with open(input_file, "r", encoding="utf-8") as f:
        with tqdm(
            total=MAX_RECORDS, desc="Обробляємо статті", unit="articles"
        ) as progress:
            for line in f:
                if len(records) >= MAX_RECORDS:
                    break

                line = line.strip()

                if not line:
                    continue

                try:
                    paper = json.loads(line)

                except json.JSONDecodeError:
                    continue

                paper_id = paper.get("id")

                abstract = (paper.get("abstract") or "").strip()
                title = (paper.get("title") or "").strip()

                # Пропускаємо неповні записи
                if not paper_id or not abstract or not title:
                    continue

                # Пропускаємо дублікати
                if paper_id in seen_ids:
                    continue

                # Беремо першу категорію як основну
                categories_raw = paper.get("categories") or ""
                categories = categories_raw.split()

                primary_category = categories[0] if categories else "unknown"

                records.append(
                    {
                        "id": paper_id,
                        "title": title.replace("\n", " ").strip(),
                        "abstract": abstract.replace("\n", " ").strip(),
                        "authors": format_authors(paper),
                        "year": extract_year(paper),
                        "category": primary_category,
                    }
                )

                seen_ids.add(paper_id)

                progress.update(1)

    return pd.DataFrame(records)


# --------------------------------------------------
# 6. Dataset statistics
# --------------------------------------------------


def print_statistics(df: pd.DataFrame) -> None:
    """
    Виводимо основну інформацію про датасет.
    """

    print("\n" + "=" * 50)
    print("СТАТИСТИКА ДАТАСЕТУ")
    print("=" * 50)

    print(f"\nЗавантажено статей: {len(df)}")

    print(f"\nРозмір датасету: {df.shape}")

    print("\nРозподіл за категоріями (топ-10):")
    print(df["category"].value_counts().head(10))

    print("\nРозподіл за роками:")
    print(df["year"].value_counts().sort_index().tail(10))

    print("\nПропущені значення:")
    print(df.isnull().sum())

    print("\nКількість дублікатів ID:")
    print(df["id"].duplicated().sum())

    print("\nТипи даних:")
    print(df.dtypes)

    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())


# --------------------------------------------------
# 7. Save dataset
# --------------------------------------------------


def save_data(df: pd.DataFrame) -> None:
    """
    Зберігаємо підготовлений датасет у форматі Parquet.
    """

    df.to_parquet(OUTPUT_FILE, index=False)

    file_size_mb = OUTPUT_FILE.stat().st_size / (1024**2)

    print(f"\nДатасет збережено: {OUTPUT_FILE}")
    print(f"Розмір файлу: {file_size_mb:.2f} MB")


# --------------------------------------------------
# 8. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 50)
    print("ARXIV DATASET PREPARATION")
    print("=" * 50)

    # Отримуємо шлях до датасету
    input_file = download_dataset()

    # Підготовка даних
    df = prepare_data(input_file)

    if df.empty:
        raise ValueError("Не вдалося завантажити жодної статті.")

    if len(df) < MAX_RECORDS:
        raise ValueError(f"Очікувалося {MAX_RECORDS} статей, отримано {len(df)}.")

    # Виведення статистики
    print_statistics(df)

    # Збереження результату
    save_data(df)

    print("\nПідготовку датасету завершено!")


if __name__ == "__main__":
    main()
