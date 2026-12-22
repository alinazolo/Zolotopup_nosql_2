import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, models


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"

MODEL_NAME = "allenai/specter2_base"

FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"

VECTOR_DIM = 768
MAX_SEQ_LENGTH = 512

NUM_PAPERS = 30

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20

EMBEDDING_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 200

TOP_K = 5

METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"

TIMEOUT = 120

TEST_QUERIES = [
    "machine learning algorithms for pattern recognition",
    "quantum mechanics and particle interactions",
    "statistical methods for data analysis",
]

load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. Select device
# --------------------------------------------------


def get_device() -> str:
    """
    Визначаємо доступний пристрій для обчислень.
    """

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


# --------------------------------------------------
# 3. Load model
# --------------------------------------------------


def load_model(device: str) -> SentenceTransformer:
    """
    Завантажуємо SPECTER2 Base із CLS pooling.
    """

    print(f"\nЗавантажуємо модель: {MODEL_NAME}")
    print(f"Пристрій: {device}")

    transformer = models.Transformer(MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)

    pooling = models.Pooling(
        transformer.get_word_embedding_dimension(), pooling_mode="cls"
    )

    model = SentenceTransformer(modules=[transformer, pooling], device=device)

    return model


# --------------------------------------------------
# 4. Select 30 papers with longest abstracts
# --------------------------------------------------


def load_longest_papers() -> pd.DataFrame:
    """
    Завантажуємо датасет і вибираємо
    30 статей із найдовшими анотаціями.
    """

    if not INPUT_PARQUET.is_file():
        raise FileNotFoundError(f"Файл не знайдено: {INPUT_PARQUET}")

    if INPUT_PARQUET.stat().st_size == 0:
        raise ValueError("Parquet-файл порожній.")

    df = pd.read_parquet(INPUT_PARQUET)

    required_columns = {"id", "title", "abstract", "year", "category"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Відсутні колонки: {missing_columns}")

    df = df.dropna(subset=list(required_columns)).copy()

    df = df.drop_duplicates(subset="id")

    df["abstract"] = df["abstract"].astype(str).str.strip()

    df = df[df["abstract"] != ""].copy()

    if len(df) < NUM_PAPERS:
        raise ValueError("Недостатньо статей для експерименту.")

    # Визначаємо довжину abstract у словах
    df["abstract_word_count"] = df["abstract"].str.split().str.len()

    # Вибираємо 30 найдовших анотацій
    selected_papers = df.nlargest(NUM_PAPERS, "abstract_word_count").reset_index(
        drop=True
    )

    print(f"\nЗагальна кількість валідних статей: {len(df)}")

    print(f"Вибрано статей: {len(selected_papers)}")

    print(
        f"Мінімальна довжина abstract: "
        f"{selected_papers['abstract_word_count'].min()} слів"
    )

    print(
        f"Максимальна довжина abstract: "
        f"{selected_papers['abstract_word_count'].max()} слів"
    )

    print(
        f"Середня довжина abstract: "
        f"{selected_papers['abstract_word_count'].mean():.2f} слів"
    )

    return selected_papers


# --------------------------------------------------
# 5. Fixed-size chunking
# --------------------------------------------------


def fixed_size_chunking(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Розбиваємо текст на чанки фіксованої
    довжини з перекриттям.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size повинен бути більше нуля.")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap повинен бути меншим за chunk_size.")

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))

        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        # Не створюємо зайвий останній чанк,
        # якщо досягнуто кінця тексту
        if end == len(words):
            break

    return chunks


# --------------------------------------------------
# 6. Semantic chunking
# --------------------------------------------------


def semantic_chunking(text: str, max_words: int = CHUNK_SIZE) -> list[str]:
    """
    Об'єднуємо речення у чанки,
    не перевищуючи максимальну кількість слів.

    Надто довгі речення розбиваємо окремо.
    """

    if max_words <= 0:
        raise ValueError("max_words повинен бути більше нуля.")

    # Нормалізуємо пробіли та перенесення рядків
    text = " ".join(text.split())

    # Розбиваємо текст на речення
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []

    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        words = sentence.split()

        sentence_word_count = len(words)

        # Якщо одне речення перевищує ліміт
        if sentence_word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

                current_chunk = []
                current_word_count = 0

            # Розбиваємо довге речення без overlap
            long_sentence_chunks = fixed_size_chunking(
                sentence, chunk_size=max_words, overlap=0
            )

            chunks.extend(long_sentence_chunks)

            continue

        # Якщо нове речення не поміщається
        if current_word_count + sentence_word_count > max_words:
            chunks.append(" ".join(current_chunk))

            current_chunk = []
            current_word_count = 0

        # Додаємо речення до поточного чанка
        current_chunk.append(sentence)

        current_word_count += sentence_word_count

    # Зберігаємо останній чанк
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# --------------------------------------------------
# 7. Prepare chunks and metadata
# --------------------------------------------------


def prepare_chunks(papers: pd.DataFrame, strategy: str) -> list[dict]:
    """
    Створюємо чанки та метадані
    для вибраної стратегії.
    """

    if strategy not in {"fixed", "semantic"}:
        raise ValueError(f"Невідома стратегія: {strategy}")

    records = []

    for _, row in papers.iterrows():
        abstract = str(row["abstract"])

        if strategy == "fixed":
            chunks = fixed_size_chunking(
                abstract, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP
            )

        else:
            chunks = semantic_chunking(abstract, max_words=CHUNK_SIZE)

        for chunk_number, chunk_text in enumerate(chunks, start=1):
            arxiv_id = str(row["id"])

            chunk_id = f"{strategy}_{arxiv_id}_{chunk_number}"

            record = {
                "id": chunk_id,
                # Текст для генерації embedding
                "text": chunk_text,
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "title": str(row["title"]),
                    "chunk_text": chunk_text,
                    "chunk_number": chunk_number,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                    # Додаткові метадані
                    "chunk_strategy": strategy,
                    "word_count": len(chunk_text.split()),
                    "total_chunks": len(chunks),
                },
            }

            records.append(record)

    if not records:
        raise ValueError("Не вдалося створити чанки.")

    print(f"\nСтратегія {strategy}: створено {len(records)} чанків")

    return records


# --------------------------------------------------
# 8. Chunk statistics
# --------------------------------------------------


def print_chunk_statistics(records: list[dict], strategy: str) -> None:
    """
    Виводимо статистику створених чанків.
    """

    word_counts = np.array([record["metadata"]["word_count"] for record in records])

    unique_papers = {record["metadata"]["arxiv_id"] for record in records}

    print("\n" + "=" * 70)
    print(f"СТАТИСТИКА: {strategy.upper()}")
    print("=" * 70)

    print(f"Кількість статей: {len(unique_papers)}")
    print(f"Кількість чанків: {len(records)}")

    print(
        f"Середня кількість чанків на статтю: {len(records) / len(unique_papers):.2f}"
    )

    print(f"Мінімальний розмір чанка: {word_counts.min()} слів")

    print(f"Максимальний розмір чанка: {word_counts.max()} слів")

    print(f"Середній розмір чанка: {word_counts.mean():.2f} слів")

    print(f"Загальна кількість слів у чанках: {word_counts.sum()}")


# --------------------------------------------------
# 9. Generate chunk embeddings
# --------------------------------------------------


def generate_embeddings(model: SentenceTransformer, records: list[dict]) -> np.ndarray:
    """
    Створюємо нормалізовані embeddings
    для всіх чанків.
    """

    texts = [
        record["metadata"]["title"] + " [SEP] " + record["text"] for record in records
    ]

    print(f"\nГенеруємо embeddings для {len(texts)} чанків...")

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    if embeddings.shape != (len(records), VECTOR_DIM):
        raise ValueError(f"Некоректна форма embeddings: {embeddings.shape}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять NaN або Infinity.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Не всі embeddings нормалізовані.")

    print(f"Форма embeddings: {embeddings.shape}")

    print(f"Норма першого вектора: {norms[0]:.6f}")

    return embeddings


# --------------------------------------------------
# 10. Initialize Pinecone
# --------------------------------------------------


def initialize_pinecone() -> Pinecone:
    """
    Ініціалізуємо клієнт Pinecone.
    """

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY відсутній у .env")

    return Pinecone(api_key=api_key)


# --------------------------------------------------
# 11. Create Pinecone index
# --------------------------------------------------


def get_or_create_index(pc: Pinecone, index_name: str):
    """
    Створюємо індекс, якщо він ще не існує,
    та очікуємо його готовності.
    """

    if index_name not in pc.list_indexes().names():
        print(f"\nСтворюємо індекс: {index_name}")

        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )

    else:
        print(f"\nІндекс вже існує: {index_name}")

    start_time = time.monotonic()

    while True:
        description = pc.describe_index(index_name)

        if description.status["ready"]:
            break

        if time.monotonic() - start_time > TIMEOUT:
            raise TimeoutError(f"Індекс {index_name} не готовий.")

        print("Очікуємо готовності індексу...")

        time.sleep(2)

    if description.dimension != VECTOR_DIM:
        raise ValueError(f"Некоректна розмірність: {index_name}")

    if description.metric != METRIC:
        raise ValueError(f"Некоректна метрика: {index_name}")

    index = pc.Index(host=description.host)

    print(f"Індекс готовий: {index_name}")

    return index


# --------------------------------------------------
# 12. Upload chunks to Pinecone
# --------------------------------------------------


def upload_chunks(
    index, records: list[dict], embeddings: np.ndarray, index_name: str
) -> int:
    """
    Завантажуємо чанки та embeddings
    у Pinecone батчами.
    """

    total_records = len(records)

    uploaded_count = 0

    print(f"\nЗавантажуємо дані: {index_name}")

    with tqdm(total=total_records, desc=index_name, unit="chunks") as progress:
        for start in range(0, total_records, UPSERT_BATCH_SIZE):
            end = min(start + UPSERT_BATCH_SIZE, total_records)

            batch = []

            for position in range(start, end):
                record = records[position]

                vector = {
                    "id": record["id"],
                    "values": embeddings[position].tolist(),
                    "metadata": record["metadata"],
                }

                batch.append(vector)

            response = index.upsert(vectors=batch)

            if response.upserted_count != len(batch):
                raise RuntimeError("Не всі чанки завантажено.")

            uploaded_count += response.upserted_count

            progress.update(response.upserted_count)

    print(f"\nЗавантажено чанків: {uploaded_count}")

    return uploaded_count


# --------------------------------------------------
# 13. Wait for index statistics
# --------------------------------------------------


def wait_for_index(index, expected_count: int) -> None:
    """
    Очікуємо оновлення статистики Pinecone.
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

    print(f"Загальна кількість векторів: {total_vectors}")

    if total_vectors > expected_count:
        print("Увага: індекс містить записи з попередніх експериментів.")


# --------------------------------------------------
# 14. Encode search query
# --------------------------------------------------


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """
    Перетворюємо пошуковий запит
    у нормалізований embedding.
    """

    if not query.strip():
        raise ValueError("Пошуковий запит порожній.")

    return model.encode(
        query, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )


# --------------------------------------------------
# 15. Search chunks
# --------------------------------------------------


def search_chunks(index, query_embedding: np.ndarray, index_name: str):
    """
    Виконуємо семантичний пошук по чанках.
    """

    print("\n" + "=" * 70)
    print(f"ІНДЕКС: {index_name}")
    print("=" * 70)

    response = index.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        include_values=False,
    )

    matches = response.matches

    if not matches:
        print("Результатів не знайдено.")

        return matches

    for rank, match in enumerate(matches, start=1):
        metadata = match.metadata or {}

        print("\n" + "-" * 70)

        print(f"Результат #{rank}")
        print(f"Chunk ID: {match.id}")
        print(f"Score: {match.score:.6f}")

        print(f"Title: {metadata.get('title', 'Unknown')}")

        print(f"arXiv ID: {metadata.get('arxiv_id', 'Unknown')}")

        print(f"Category: {metadata.get('category', 'Unknown')}")

        print(f"Year: {metadata.get('year', 'Unknown')}")

        print(f"Chunk number: {metadata.get('chunk_number', 'Unknown')}")

        print(f"Word count: {metadata.get('word_count', 'Unknown')}")

        chunk_text = str(metadata.get("chunk_text", ""))

        print(f"Chunk text: {chunk_text[:500]}")

    return matches


# --------------------------------------------------
# 16. Compare search results
# --------------------------------------------------


def compare_search_results(fixed_matches, semantic_matches) -> None:
    """
    Порівнюємо результати пошуку
    за двома стратегіями chunking.
    """

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
    print("=" * 70)

    fixed_papers = {match.metadata["arxiv_id"] for match in fixed_matches}

    semantic_papers = {match.metadata["arxiv_id"] for match in semantic_matches}

    common_papers = fixed_papers & semantic_papers

    union_papers = fixed_papers | semantic_papers

    jaccard = len(common_papers) / len(union_papers) if union_papers else 0.0

    for label, matches in [
        ("Fixed-size", fixed_matches),
        ("Semantic", semantic_matches),
    ]:
        print(f"\n{label}")

        print(f"Знайдено чанків: {len(matches)}")

        if not matches:
            continue

        scores = [match.score for match in matches]

        print(f"Середній score: {np.mean(scores):.6f}")

        print(f"Найвищий score: {max(scores):.6f}")

    print(f"\nУнікальних статей Fixed-size: {len(fixed_papers)}")

    print(f"Унікальних статей Semantic: {len(semantic_papers)}")

    print(f"Спільних статей: {len(common_papers)}")

    print(f"Jaccard similarity: {jaccard:.2%}")

    print("Спільні arXiv ID:", sorted(common_papers))


# --------------------------------------------------
# 17. Run test queries
# --------------------------------------------------


def run_search_experiments(
    model: SentenceTransformer, fixed_index, semantic_index
) -> None:
    """
    Виконуємо однакові тестові запити
    для обох індексів.
    """

    for query_number, query in enumerate(TEST_QUERIES, start=1):
        print("\n" + "=" * 70)
        print(f"ТЕСТОВИЙ ЗАПИТ #{query_number}")
        print("=" * 70)

        print(f"\nQuery: {query}")

        query_embedding = encode_query(model, query)

        fixed_matches = search_chunks(fixed_index, query_embedding, FIXED_INDEX_NAME)

        semantic_matches = search_chunks(
            semantic_index, query_embedding, SEMANTIC_INDEX_NAME
        )

        compare_search_results(fixed_matches, semantic_matches)


# --------------------------------------------------
# 18. Compare chunking statistics
# --------------------------------------------------


def compare_chunking_statistics(
    fixed_records: list[dict], semantic_records: list[dict]
) -> None:
    """
    Порівнюємо кількість та розмір чанків.
    """

    comparison = []

    for strategy, records in [
        ("Fixed-size", fixed_records),
        ("Semantic", semantic_records),
    ]:
        word_counts = [record["metadata"]["word_count"] for record in records]

        comparison.append(
            {
                "Strategy": strategy,
                "Total chunks": len(records),
                "Min words": min(word_counts),
                "Max words": max(word_counts),
                "Avg words": round(np.mean(word_counts), 2),
                "Total words": sum(word_counts),
            }
        )

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ СТРАТЕГІЙ CHUNKING")
    print("=" * 70)

    comparison_df = pd.DataFrame(comparison)

    print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 19. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 70)
    print("ARXIV CHUNKING AND SEMANTIC SEARCH")
    print("=" * 70)

    # 1. Вибираємо 30 найдовших статей
    papers = load_longest_papers()

    # 2. Створюємо fixed-size chunks
    fixed_records = prepare_chunks(papers, strategy="fixed")

    # 3. Створюємо semantic chunks
    semantic_records = prepare_chunks(papers, strategy="semantic")

    # 4. Виводимо статистику
    print_chunk_statistics(fixed_records, "fixed")

    print_chunk_statistics(semantic_records, "semantic")

    compare_chunking_statistics(fixed_records, semantic_records)

    # 5. Завантажуємо модель
    device = get_device()

    model = load_model(device)

    # 6. Генеруємо embeddings
    fixed_embeddings = generate_embeddings(model, fixed_records)

    semantic_embeddings = generate_embeddings(model, semantic_records)

    # 7. Ініціалізуємо Pinecone
    pc = initialize_pinecone()

    # 8. Створюємо окремі індекси
    fixed_index = get_or_create_index(pc, FIXED_INDEX_NAME)

    semantic_index = get_or_create_index(pc, SEMANTIC_INDEX_NAME)

    # 9. Завантажуємо fixed-size chunks
    fixed_count = upload_chunks(
        fixed_index, fixed_records, fixed_embeddings, FIXED_INDEX_NAME
    )

    # 10. Завантажуємо semantic chunks
    semantic_count = upload_chunks(
        semantic_index, semantic_records, semantic_embeddings, SEMANTIC_INDEX_NAME
    )

    # 11. Перевіряємо статистику індексів
    print(f"\nІндекс: {FIXED_INDEX_NAME}")

    wait_for_index(fixed_index, fixed_count)

    print(f"\nІндекс: {SEMANTIC_INDEX_NAME}")

    wait_for_index(semantic_index, semantic_count)

    # 12. Виконуємо пошукові експерименти
    run_search_experiments(model, fixed_index, semantic_index)

    print("\n" + "=" * 70)
    print("CHUNKING EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
