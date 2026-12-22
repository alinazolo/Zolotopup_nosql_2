import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"

INPUT_EMBEDDINGS = BASE_DIR / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"

VECTOR_DIM = 768
BATCH_SIZE = 200

METRIC = "cosine"

CLOUD = "aws"
REGION = "us-east-1"

TIMEOUT = 120

load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. Initialize Pinecone client
# --------------------------------------------------


def initialize_pinecone() -> Pinecone:
    """
    Ініціалізуємо клієнт Pinecone
    за допомогою API-ключа.
    """

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY відсутній у файлі .env")

    pc = Pinecone(api_key=api_key)

    print("Клієнт Pinecone ініціалізовано.")

    return pc


# --------------------------------------------------
# 3. Create and connect to index
# --------------------------------------------------


def get_or_create_index(pc: Pinecone):
    """
    Створюємо індекс, якщо він ще не існує,
    очікуємо готовності та підключаємося до нього.
    """

    if INDEX_NAME not in pc.list_indexes().names():
        print(f"\nСтворюємо індекс: {INDEX_NAME}")

        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )

    else:
        print(f"\nІндекс вже існує: {INDEX_NAME}")

    # Очікуємо готовності індексу
    start_time = time.monotonic()

    while True:
        description = pc.describe_index(INDEX_NAME)

        if description.status["ready"]:
            break

        if time.monotonic() - start_time > TIMEOUT:
            raise TimeoutError("Індекс не готовий до використання.")

        print("Очікуємо готовності індексу...")

        time.sleep(2)

    # Перевіряємо розмірність індексу
    if description.dimension != VECTOR_DIM:
        raise ValueError(
            f"Некоректна розмірність індексу: "
            f"{description.dimension}. "
            f"Очікується: {VECTOR_DIM}."
        )

    # Перевіряємо метрику схожості
    if description.metric != METRIC:
        raise ValueError(
            f"Некоректна метрика: {description.metric}. Очікується: {METRIC}."
        )

    # Підключаємося до індексу
    index = pc.Index(host=description.host)

    print("Індекс готовий до використання.")
    print(f"Назва: {INDEX_NAME}")
    print(f"Розмірність: {VECTOR_DIM}")
    print(f"Метрика: {METRIC}")

    return index


# --------------------------------------------------
# 4. Load dataset and embeddings
# --------------------------------------------------


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """
    Завантажуємо датасет із Parquet
    та embeddings із NumPy-файлу.
    """

    for file_path in [INPUT_PARQUET, INPUT_EMBEDDINGS]:
        if not file_path.is_file():
            raise FileNotFoundError(f"Файл не знайдено: {file_path}")

        if file_path.stat().st_size == 0:
            raise ValueError(f"Файл порожній: {file_path}")

    # Завантажуємо датасет
    df = pd.read_parquet(INPUT_PARQUET)

    # Завантажуємо embeddings
    embeddings = np.load(INPUT_EMBEDDINGS, allow_pickle=False)

    print(f"\nЗавантажено статей: {len(df)}")
    print(f"Форма embeddings: {embeddings.shape}")

    return df, embeddings


# --------------------------------------------------
# 5. Validate data
# --------------------------------------------------


def validate_data(df: pd.DataFrame, embeddings: np.ndarray) -> None:
    """
    Перевіряємо структуру датасету,
    кількість записів та розмірність embeddings.
    """

    required_columns = {"id", "title", "abstract", "authors", "year", "category"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Відсутні колонки: {missing_columns}")

    if df.empty:
        raise ValueError("Датасет порожній.")

    if embeddings.ndim != 2:
        raise ValueError("Embeddings повинні бути двовимірним масивом.")

    if len(df) != len(embeddings):
        raise ValueError("Кількість статей не відповідає кількості embeddings.")

    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Некоректна розмірність embeddings: {embeddings.shape[1]}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять NaN або Infinity.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Датасет містить пропущені значення.")

    if df["id"].duplicated().any():
        raise ValueError("Датасет містить дублікати arxiv_id.")

    # Перевіряємо нормалізацію
    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Не всі embeddings нормалізовані.")

    print("\nПеревірку даних пройдено успішно.")


# --------------------------------------------------
# 6. Prepare vector
# --------------------------------------------------


def prepare_vector(row: pd.Series, embedding: np.ndarray, position: int) -> dict:
    """
    Формуємо об'єкт для завантаження в Pinecone.

    Кожен об'єкт містить:
    - унікальний ID;
    - векторне представлення;
    - метадані наукової статті.
    """

    return {
        "id": f"paper_{position}",
        "values": embedding.tolist(),
        "metadata": {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            "abstract": str(row["abstract"])[:500],
            "authors": str(row["authors"])[:200],
            "year": int(row["year"]),
            "category": str(row["category"]),
        },
    }


# --------------------------------------------------
# 7. Upload vectors in batches
# --------------------------------------------------


def upload_vectors(index, df: pd.DataFrame, embeddings: np.ndarray) -> int:
    """
    Завантажуємо embeddings та метадані
    у Pinecone батчами по 200 записів.
    """

    total_records = len(df)
    uploaded_count = 0

    print("\nЗавантажуємо вектори в Pinecone...")

    with tqdm(
        total=total_records, desc="Uploading vectors", unit="vectors"
    ) as progress:
        for start in range(0, total_records, BATCH_SIZE):
            end = min(start + BATCH_SIZE, total_records)

            batch = []

            for position in range(start, end):
                row = df.iloc[position]

                embedding = embeddings[position]

                vector = prepare_vector(row, embedding, position)

                batch.append(vector)

            # Завантажуємо батч у Pinecone
            response = index.upsert(vectors=batch)

            if response.upserted_count != len(batch):
                raise RuntimeError("Не всі вектори батчу завантажено.")

            uploaded_count += response.upserted_count

            progress.update(response.upserted_count)

    print(f"\nЗавантажено векторів: {uploaded_count}")

    return uploaded_count


# --------------------------------------------------
# 8. Index statistics
# --------------------------------------------------


def print_index_statistics(index, expected_count: int) -> None:
    """
    Виводимо статистику індексу Pinecone.

    Враховуємо можливу затримку оновлення
    статистики після завантаження.
    """

    start_time = time.monotonic()

    while True:
        stats = index.describe_index_stats()

        total_vectors = stats.total_vector_count

        if total_vectors >= expected_count:
            break

        if time.monotonic() - start_time > TIMEOUT:
            print("Увага: статистика індексу ще не повністю оновилася.")
            break

        time.sleep(3)

    print("\n" + "=" * 50)
    print("СТАТИСТИКА ІНДЕКСУ PINECONE")
    print("=" * 50)

    print(f"\nНазва індексу: {INDEX_NAME}")
    print(f"Розмірність векторів: {stats.dimension}")
    print(f"Метрика схожості: {METRIC}")
    print(f"Загальна кількість векторів: {total_vectors}")

    print("\nПовна статистика індексу:")
    print(stats)

    if total_vectors > expected_count:
        print("\nУвага: індекс містить більше векторів, ніж поточний датасет.")


# --------------------------------------------------
# 9. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 50)
    print("ARXIV DATA UPLOAD TO PINECONE")
    print("=" * 50)

    # Завантажуємо датасет та embeddings
    df, embeddings = load_data()

    # Перевіряємо дані
    validate_data(df, embeddings)

    # Ініціалізуємо Pinecone
    pc = initialize_pinecone()

    # Створюємо індекс або підключаємося до існуючого
    index = get_or_create_index(pc)

    # Завантажуємо embeddings та метадані
    uploaded_count = upload_vectors(index, df, embeddings)

    # Виводимо статистику індексу
    print_index_statistics(index, uploaded_count)

    print("\nЗавантаження даних завершено!")


if __name__ == "__main__":
    main()
