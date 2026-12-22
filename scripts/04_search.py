import os
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"
INPUT_EMBEDDINGS = BASE_DIR / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

VECTOR_DIM = 768
MAX_SEQ_LENGTH = 512
TOP_K = 5

CURRENT_YEAR = datetime.now().year

SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"

FILTER_QUERY = "reinforcement learning"

load_dotenv(BASE_DIR / ".env")

# --------------------------------------------------
# 2. Select device
# --------------------------------------------------
def get_device() -> str:
    """
    Визначаємо доступний пристрій для обчислень.
    """

    if torch.cuda.is_available():
        return "cuba"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"

# --------------------------------------------------
# 3. Connect to Pinecone
# --------------------------------------------------

def connect_to_pinecone():
    """
    Підключаємося до наявного індексу Pinecone.
    """

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY відсутній у файлі .env")

    pc = Pinecone(api_key=api_key)

    if INDEX_NAME not in pc.list_indexes().names():
        raise ValueError(
            f"Індекс {INDEX_NAME} не існує. Спочатку запустіть 03_load_to_pinecone.py"
        )
    description = pc.describe_index(INDEX_NAME)

    if description.dimension != VECTOR_DIM:
        raise ValueError("Розмірність індексу не відповідає моделі.")

    if description.metric != "cosine":
        raise ValueError(
            "Очікується індекс із метрикою cosine."
        )

    index = pc.Index(host=description.host)

    print(f"Підключено до індексу: {INDEX_NAME}")

    stats = index.describe_index_stats()

    print(f"Кількість векторів: {stats.total_vector_count}")

    return index

# --------------------------------------------------
# 4. Load model
# --------------------------------------------------


def load_model(device: str) -> SentenceTransformer:
    """
    Завантажуємо SPECTER2 Base із CLS pooling.

    Конфігурація повинна відповідати моделі,
    використаній у 02_embed.py.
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
# 5. Load local data
# --------------------------------------------------

def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """
    Завантажуємо локальний датасет та embeddings.
    """

    for file_path in [INPUT_PARQUET, INPUT_EMBEDDINGS]:
        if not file_path.is_file():
            raise FileNotFoundError(f"Файл не знайдено: {file_path}")

        if file_path.stat().st_size == 0:
            raise ValueError(f"Файл порожній: {file_path}")

    df = pd.read_parquet(INPUT_PARQUET)

    embeddings = np.load(INPUT_EMBEDDINGS, allow_pickle=False)

    if df.empty:
        raise ValueError("Датасет порожній.")

    if embeddings.ndim != 2:
        raise ValueError("Embeddings повинні бути двовимірним масивом.")

    if len(df) != len(embeddings):
        raise ValueError("Кількість статей та embeddings не збігається.")

    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError("Некоректна розмірність embeddings.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять некоректні значення.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Локальні embeddings не нормалізовані.")

    print(f"\nЗавантажено статей: {len(df)}")
    print(f"Форма embeddings: {embeddings.shape}")

    return df, embeddings

# --------------------------------------------------
# 6. Encode query
# --------------------------------------------------


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """
    Перетворюємо текстовий запит
    у нормалізований вектор розмірності 768.
    """

    if not query.strip():
        raise ValueError("Пошуковий запит порожній.")

    query_embedding = model.encode(
        query, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )

    if query_embedding.shape != (VECTOR_DIM,):
        raise ValueError("Некоректна розмірність вектора запиту.")

    return query_embedding

# --------------------------------------------------
# 7. Print Pinecone search results
# --------------------------------------------------


def print_search_results(matches, papers_by_id: pd.DataFrame) -> None:
    """
    Виводимо результати семантичного пошуку.

    Повний abstract отримуємо з локального датасету.
    """

    if not matches:
        print("Статей за заданими умовами не знайдено.")
        return

    for rank, match in enumerate(matches, start=1):
        metadata = match.metadata or {}

        arxiv_id = str(metadata.get("arxiv_id", ""))

        abstract = metadata.get("abstract", "")

        # Отримуємо повний abstract із Parquet
        if arxiv_id in papers_by_id.index:
            abstract = papers_by_id.loc[arxiv_id, "abstract"]

        print("\n" + "-" * 70)

        print(f"Результат #{rank}")
        print(f"Vector ID: {match.id}")
        print(f"Score: {match.score:.6f}")

        print(f"Title: {metadata.get('title', 'Unknown')}")

        print(f"Category: {metadata.get('category', 'Unknown')}")

        print(f"Year: {metadata.get('year', 'Unknown')}")

        print(f"arXiv ID: {arxiv_id}")
        print(f"Abstract: {str(abstract)[:500]}")


# --------------------------------------------------
# 8. Semantic search in Pinecone
# --------------------------------------------------

def semantic_search(
    index,
    query_embedding: np.ndarray,
    papers_by_id: pd.DataFrame,
    metadata_filter: dict | None = None,
):
    """
    Виконуємо семантичний пошук у Pinecone.

    За потреби застосовуємо фільтрацію
    за метаданими.
    """

    search_params = {
        "vector": query_embedding.tolist(),
        "top_k": TOP_K,
        "include_metadata": True,
        "include_values": False,
    }

    if metadata_filter is not None:
        search_params["filter"] = metadata_filter

    response = index.query(**search_params)

    matches = response.matches

    print_search_results(matches, papers_by_id)

    return matches


# --------------------------------------------------
# 9. Pure semantic search
# --------------------------------------------------


def run_pure_search(index, model: SentenceTransformer, papers_by_id: pd.DataFrame):
    """
    Чистий семантичний пошук без фільтрів.
    """

    print("\n" + "=" * 70)
    print("1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК")
    print("=" * 70)

    print(f"\nQuery: {SEMANTIC_QUERY}")

    query_embedding = encode_query(model, SEMANTIC_QUERY)

    matches = semantic_search(index, query_embedding, papers_by_id)

    return query_embedding, matches


# --------------------------------------------------
# 10. Filtered semantic search
# --------------------------------------------------


def run_filtered_search(
    index, model: SentenceTransformer, papers_by_id: pd.DataFrame
) -> None:
    """
    Порівнюємо результати пошуку
    за різними умовами фільтрації.
    """

    print("\n" + "=" * 70)
    print("2. СЕМАНТИЧНИЙ ПОШУК ІЗ ФІЛЬТРАЦІЄЮ")
    print("=" * 70)

    print(f"\nQuery: {FILTER_QUERY}")

    query_embedding = encode_query(model, FILTER_QUERY)

    # Приклад A:
    # останні 5 календарних років,
    # включаючи поточний рік

    min_year = CURRENT_YEAR - 4

    filter_a = {
        "year": {"$gte": min_year, "$lte": CURRENT_YEAR},
        "category": {"$eq": "cs.LG"},
    }

    print("\n" + "=" * 70)
    print("ПРИКЛАД A")
    print("=" * 70)

    print(f"Період: {min_year}–{CURRENT_YEAR}")

    print("Категорія: cs.LG")

    matches_a = semantic_search(
        index, query_embedding, papers_by_id, metadata_filter=filter_a
    )

    # Приклад B:
    # статті до 2015 року, будь-яка категорія

    filter_b = {"year": {"$lt": 2015}}

    print("\n" + "=" * 70)
    print("ПРИКЛАД B")
    print("=" * 70)

    print("Період: до 2015 року")
    print("Категорія: будь-яка")

    matches_b = semantic_search(
        index, query_embedding, papers_by_id, metadata_filter=filter_b
    )

    compare_filtered_results(matches_a, matches_b)


# --------------------------------------------------
# 11. Compare filtered results
# --------------------------------------------------


def compare_filtered_results(matches_a, matches_b) -> None:
    """
    Порівнюємо результати двох пошукових вибірок.
    """

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ РЕЗУЛЬТАТІВ A ТА B")
    print("=" * 70)

    for label, matches in [("Приклад A", matches_a), ("Приклад B", matches_b)]:
        print(f"\n{label}")
        print(f"Знайдено статей: {len(matches)}")

        if not matches:
            print("Відсутні результати.")
            continue

        scores = [match.score for match in matches]

        years = [int(match.metadata["year"]) for match in matches]

        categories = sorted({match.metadata["category"] for match in matches})

        print(f"Середній score: {np.mean(scores):.6f}")

        print(f"Найвищий score: {max(scores):.6f}")

        print(f"Діапазон років: {min(years)}–{max(years)}")

        print(f"Категорії: {', '.join(categories)}")

    print("\nПояснення:")

    print("Приклад A обмежує пошук сучасними статтями категорії Machine Learning.")

    print(
        "Приклад B дозволяє знаходити більш ранні дослідження незалежно від категорії."
    )

    print(
        "Фільтри змінюють множину документів, серед яких виконується семантичний пошук."
    )

    if not matches_a or not matches_b:
        print(
            "Відсутність результатів може бути пов'язана з обмеженим складом датасету."
        )


# --------------------------------------------------
# 12. Calculate local similarity metrics
# --------------------------------------------------


def calculate_metrics(
    embeddings: np.ndarray, query_embedding: np.ndarray
) -> dict[str, np.ndarray]:
    """
    Обчислюємо три метрики:

    1. Cosine similarity.
    2. Dot product.
    3. L2-distance.
    """

    # Dot product
    dot_product = embeddings @ query_embedding

    # Cosine similarity
    document_norms = np.linalg.norm(embeddings, axis=1)

    query_norm = np.linalg.norm(query_embedding)

    cosine_similarity = dot_product / (document_norms * query_norm)

    # Euclidean distance
    l2_distance = np.linalg.norm(embeddings - query_embedding, axis=1)

    return {
        "cosine": cosine_similarity,
        "dot_product": dot_product,
        "l2_distance": l2_distance,
    }


# --------------------------------------------------
# 13. Get top-K local results
# --------------------------------------------------


def get_top_indices(scores: np.ndarray, metric: str) -> np.ndarray:
    """
    Для cosine та dot product:
    більший score означає більшу схожість.

    Для L2-distance:
    менша відстань означає більшу схожість.
    """

    if metric == "l2_distance":
        return np.argsort(scores, kind="stable")[:TOP_K]

    return np.argsort(-scores, kind="stable")[:TOP_K]


# --------------------------------------------------
# 14. Print local search results
# --------------------------------------------------


def print_local_results(
    df: pd.DataFrame, scores: np.ndarray, top_indices: np.ndarray, metric: str
) -> None:
    """
    Виводимо топ-5 статей для заданої метрики.
    """

    print("\n" + "=" * 70)
    print(f"МЕТРИКА: {metric.upper()}")
    print("=" * 70)

    for rank, position in enumerate(top_indices, start=1):
        row = df.iloc[position]

        print("\n" + "-" * 70)

        print(f"Результат #{rank}")
        print(f"Vector ID: paper_{position}")
        print(f"Score: {scores[position]:.6f}")
        print(f"Title: {row['title']}")
        print(f"Category: {row['category']}")
        print(f"Year: {row['year']}")
        print(f"arXiv ID: {row['id']}")

        print(f"Abstract: {str(row['abstract'])[:300]}")


# --------------------------------------------------
# 15. Compare local metrics
# --------------------------------------------------


def compare_local_metrics(
    df: pd.DataFrame, embeddings: np.ndarray, query_embedding: np.ndarray
) -> dict[str, np.ndarray]:
    """
    Порівнюємо ранжування документів
    за трьома метриками схожості.
    """

    print("\n" + "=" * 70)
    print("3. ПОРІВНЯННЯ ЛОКАЛЬНИХ МЕТРИК")
    print("=" * 70)

    print(f"\nQuery: {SEMANTIC_QUERY}")

    metrics = calculate_metrics(embeddings, query_embedding)

    rankings = {}

    for metric, scores in metrics.items():
        top_indices = get_top_indices(scores, metric)

        rankings[metric] = top_indices

        print_local_results(df, scores, top_indices, metric)

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ МЕТРИК")
    print("=" * 70)

    comparison = pd.DataFrame(
        {
            "Rank": np.arange(1, len(rankings["cosine"]) + 1),
            "Cosine": [f"paper_{i}" for i in rankings["cosine"]],
            "Dot Product": [f"paper_{i}" for i in rankings["dot_product"]],
            "L2 Distance": [f"paper_{i}" for i in rankings["l2_distance"]],
        }
    )

    print(comparison.to_string(index=False))

    cosine_dot_equal = np.allclose(metrics["cosine"], metrics["dot_product"], atol=1e-6)

    print(f"\nCosine ≈ Dot Product: {cosine_dot_equal}")

    same_cosine_dot = np.array_equal(rankings["cosine"], rankings["dot_product"])

    same_cosine_l2 = np.array_equal(rankings["cosine"], rankings["l2_distance"])

    print(f"Однакове ранжування Cosine / Dot: {same_cosine_dot}")

    print(f"Однакове ранжування Cosine / L2: {same_cosine_l2}")

    # Перевіряємо математичний зв'язок:
    # L2² = 2 - 2 * cosine

    l2_relation = np.allclose(
        metrics["l2_distance"] ** 2, 2 - 2 * metrics["cosine"], atol=1e-5
    )

    print(f"Виконується L2² = 2 - 2 * cosine: {l2_relation}")

    return rankings


# --------------------------------------------------
# 16. Compare Pinecone and local search
# --------------------------------------------------


def compare_pinecone_local(pinecone_matches, local_indices: np.ndarray) -> None:
    """
    Порівнюємо результати Pinecone
    з точним локальним cosine search.
    """

    print("\n" + "=" * 70)
    print("4. PINECONE VS LOCAL SEARCH")
    print("=" * 70)

    pinecone_ids = [match.id for match in pinecone_matches]

    local_ids = [f"paper_{i}" for i in local_indices]

    common_ids = set(pinecone_ids) & set(local_ids)

    comparison = pd.DataFrame(
        {"Pinecone": pd.Series(pinecone_ids), "Local Cosine": pd.Series(local_ids)}
    )

    comparison.index += 1

    print(comparison.to_string())

    if not local_ids:
        print("Локальні результати відсутні.")
        return

    recall_at_k = len(common_ids) / len(local_ids)

    print(f"\nСпільних результатів: {len(common_ids)}/{len(local_ids)}")

    print(f"Recall@{TOP_K}: {recall_at_k:.2%}")

    print(f"Ідентичний порядок: {pinecone_ids == local_ids}")

    print(
        "\nМожливі відмінності пов'язані "
        "з приблизним пошуком, числовою точністю "
        "або станом індексу Pinecone."
    )


# --------------------------------------------------
# 17. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 70)
    print("ARXIV SEMANTIC SEARCH")
    print("=" * 70)

    # Завантажуємо локальні дані
    df, embeddings = load_data()

    # Створюємо індекс DataFrame за arxiv_id
    papers_by_id = df.copy()

    papers_by_id["id"] = papers_by_id["id"].astype(str)

    papers_by_id = papers_by_id.set_index("id", verify_integrity=True)

    # Підключаємося до Pinecone
    index = connect_to_pinecone()

    # Завантажуємо модель
    device = get_device()

    model = load_model(device)

    # 1. Чистий семантичний пошук
    query_embedding, pinecone_matches = run_pure_search(index, model, papers_by_id)

    # 2. Пошук із фільтрацією
    run_filtered_search(index, model, papers_by_id)

    # 3. Порівняння локальних метрик
    rankings = compare_local_metrics(df, embeddings, query_embedding)

    # 4. Порівняння Pinecone та локального пошуку
    compare_pinecone_local(pinecone_matches, rankings["cosine"])

    print("\nСемантичний пошук завершено!")


if __name__ == "__main__":
    main()
