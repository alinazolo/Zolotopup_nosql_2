from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer, models


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"

EMBEDDINGS_DIR = BASE_DIR / "embeddings"
OUTPUT_FILE = EMBEDDINGS_DIR / "embeddings.npy"

MODEL_NAME = "allenai/specter2_base"

BATCH_SIZE = 64
MAX_SEQ_LENGTH = 512
EXPECTED_DIMENSION = 768


# --------------------------------------------------
# 2. Select device
# --------------------------------------------------


def get_device() -> str:
    """
    Визначаємо доступний пристрій для обчислень:
    CUDA, Apple Silicon MPS або CPU.
    """

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


# --------------------------------------------------
# 3. Load dataset
# --------------------------------------------------


def load_data() -> pd.DataFrame:
    """
    Завантажуємо підготовлений датасет із Parquet.
    """

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Датасет не знайдено: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    required_columns = {"title", "abstract"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Датасет повинен містити title та abstract.")

    if df.empty:
        raise ValueError("Датасет порожній.")

    print(f"Датасет завантажено: {INPUT_FILE}")
    print(f"Кількість статей: {len(df)}")

    return df


# --------------------------------------------------
# 4. Prepare texts
# --------------------------------------------------


def prepare_texts(df: pd.DataFrame) -> list[str]:
    """
    Об'єднуємо заголовок та анотацію статті
    за допомогою спеціального токена [SEP].

    Формат: title + " [SEP] " + abstract
    """

    titles = df["title"].fillna("").astype(str)
    abstracts = df["abstract"].fillna("").astype(str)

    texts = (titles + " [SEP] " + abstracts).tolist()

    print(f"\nПідготовлено текстів: {len(texts)}")

    print("\nПриклад підготовленого тексту:")
    print(texts[0][:500])

    return texts


# --------------------------------------------------
# 5. Load SPECTER2 model
# --------------------------------------------------


def load_model(device: str) -> SentenceTransformer:
    """
    Завантажуємо попередньо навчену модель
    allenai/specter2_base з Hugging Face.

    Використовуємо CLS pooling відповідно
    до способу отримання embeddings у SPECTER2.
    """

    print(f"\nЗавантажуємо модель: {MODEL_NAME}")
    print(f"Пристрій: {device}")

    transformer = models.Transformer(MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)

    pooling = models.Pooling(
        transformer.get_word_embedding_dimension(), pooling_mode="cls"
    )

    model = SentenceTransformer(modules=[transformer, pooling], device=device)

    print("Модель успішно завантажено.")

    return model


# --------------------------------------------------
# 6. Generate embeddings
# --------------------------------------------------


def generate_embeddings(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """
    Генеруємо нормалізовані embeddings
    з використанням батчевої обробки.
    """

    print("\nГенеруємо embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embeddings


# --------------------------------------------------
# 7. Validate embeddings
# --------------------------------------------------


def validate_embeddings(embeddings: np.ndarray, expected_count: int) -> None:
    """
    Перевіряємо кількість, розмірність
    та нормалізацію embeddings.
    """

    if embeddings.ndim != 2:
        raise ValueError("Очікується двовимірний масив embeddings.")

    if embeddings.shape[0] != expected_count:
        raise ValueError("Кількість embeddings не відповідає кількості текстів.")

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Очікувана розмірність: {EXPECTED_DIMENSION}, "
            f"отримана: {embeddings.shape[1]}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять NaN або нескінченні значення.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Не всі embeddings нормалізовані.")

    print("\n" + "=" * 50)
    print("СТАТИСТИКА EMBEDDINGS")
    print("=" * 50)

    print(f"Оброблено текстів: {embeddings.shape[0]}")
    print(f"Розмірність: {embeddings.shape[1]}")
    print(f"Форма масиву: {embeddings.shape}")
    print(f"Тип даних: {embeddings.dtype}")
    print(f"Норма першого embedding: {norms[0]:.6f}")

    print("\nПеревірку embeddings пройдено успішно.")


# --------------------------------------------------
# 8. Save embeddings
# --------------------------------------------------


def save_embeddings(embeddings: np.ndarray) -> None:
    """
    Створюємо директорію embeddings
    та зберігаємо масив у форматі NumPy.
    """

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_FILE, embeddings)

    file_size_mb = OUTPUT_FILE.stat().st_size / (1024**2)

    print(f"\nEmbeddings збережено: {OUTPUT_FILE}")
    print(f"Розмір файлу: {file_size_mb:.2f} MB")


# --------------------------------------------------
# 9. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 50)
    print("ARXIV EMBEDDINGS GENERATION")
    print("=" * 50)

    # Визначаємо пристрій
    device = get_device()

    # Завантажуємо датасет
    df = load_data()

    # Готуємо тексти
    texts = prepare_texts(df)

    # Завантажуємо модель
    model = load_model(device)

    # Генеруємо embeddings
    embeddings = generate_embeddings(model, texts)

    # Перевіряємо результат
    validate_embeddings(embeddings, len(texts))

    # Зберігаємо embeddings
    save_embeddings(embeddings)

    print("\nГенерацію embeddings завершено!")


if __name__ == "__main__":
    main()
