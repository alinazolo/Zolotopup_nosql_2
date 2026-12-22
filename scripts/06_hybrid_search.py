import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

VECTOR_DIM = 768
MAX_SEQ_LENGTH = 512

TOP_K = 10
DISPLAY_TOP_K = 5

RRF_K = 60
ALTERNATIVE_RRF_K = 1

TEST_QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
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
# 3. Load dataset
# --------------------------------------------------


def load_data() -> pd.DataFrame:
    """
    Завантажуємо підготовлений датасет.
    """

    if not INPUT_PARQUET.is_file():
        raise FileNotFoundError(f"Файл не знайдено: {INPUT_PARQUET}")

    if INPUT_PARQUET.stat().st_size == 0:
        raise ValueError("Parquet-файл порожній.")

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)

    required_columns = {"id", "title", "abstract", "authors", "year", "category"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Відсутні колонки: {missing_columns}")

    if df.empty:
        raise ValueError("Датасет порожній.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Датасет містить пропущені значення.")

    if df["id"].duplicated().any():
        raise ValueError("Датасет містить дублікати arXiv ID.")

    print(f"\nЗавантажено статей: {len(df)}")

    return df


# --------------------------------------------------
# 4. Text tokenization
# --------------------------------------------------


def tokenize(text: str) -> list[str]:
    """
    Перетворюємо текст на список токенів.
    """

    return re.findall(r"\b\w+\b", text.lower())


# --------------------------------------------------
# 5. Build BM25 index
# --------------------------------------------------


def build_bm25_index(df: pd.DataFrame) -> BM25Okapi:
    """
    Створюємо локальний BM25-індекс
    за заголовками та анотаціями статей.
    """

    print("\nСтворюємо локальний BM25-індекс...")

    corpus = (df["title"].astype(str) + " " + df["abstract"].astype(str)).tolist()

    tokenized_corpus = [tokenize(document) for document in corpus]

    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25-індекс створено.")
    print(f"Кількість документів: {len(corpus)}")
    print(f"Середня довжина документа: {bm25.avgdl:.2f}")

    return bm25


# --------------------------------------------------
# 6. Connect to Pinecone
# --------------------------------------------------


def initialize_pinecone():
    """
    Підключаємося до наявного індексу Pinecone.
    """

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY відсутній у .env")

    pc = Pinecone(api_key=api_key)

    if INDEX_NAME not in pc.list_indexes().names():
        raise ValueError(
            f"Індекс {INDEX_NAME} не знайдено. "
            "Спочатку запустіть 03_load_to_pinecone.py"
        )

    description = pc.describe_index(INDEX_NAME)

    if not description.status["ready"]:
        raise RuntimeError("Індекс ще не готовий.")

    if description.dimension != VECTOR_DIM:
        raise ValueError("Некоректна розмірність індексу.")

    if description.metric != "cosine":
        raise ValueError("Очікується метрика cosine.")

    index = pc.Index(host=description.host)

    stats = index.describe_index_stats()

    print(f"\nПідключено до індексу: {INDEX_NAME}")
    print(f"Розмірність: {stats.dimension}")
    print(f"Кількість векторів: {stats.total_vector_count}")

    return index


# --------------------------------------------------
# 7. Load embedding model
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
# 8. Encode search query
# --------------------------------------------------


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """
    Перетворюємо пошуковий запит
    у нормалізований embedding.
    """

    if not query.strip():
        raise ValueError("Пошуковий запит порожній.")

    embedding = model.encode(
        query, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )

    if embedding.shape != (VECTOR_DIM,):
        raise ValueError("Некоректна розмірність embedding.")

    if not np.isfinite(embedding).all():
        raise ValueError("Embedding містить NaN або Infinity.")

    return embedding


# --------------------------------------------------
# 9. BM25 search
# --------------------------------------------------


def bm25_search(
    query: str, bm25: BM25Okapi, df: pd.DataFrame, top_k: int = TOP_K
) -> list[dict]:
    """
    Виконуємо лексичний пошук за допомогою BM25.
    """

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    # Обчислюємо BM25 score для всіх документів
    scores = bm25.get_scores(query_tokens)

    # Відбираємо документи зі збігом токенів.
    # Це також виключає випадкові результати,
    # якщо жодного слова запиту немає в корпусі.
    candidate_indices = [
        position
        for position, frequencies in enumerate(bm25.doc_freqs)
        if any(token in frequencies for token in query_tokens)
    ]

    # Сортуємо за спаданням BM25 score
    top_indices = sorted(
        candidate_indices, key=lambda position: (-scores[position], position)
    )[:top_k]

    results = []

    for rank, position in enumerate(top_indices, start=1):
        row = df.iloc[position]

        results.append(
            {
                "id": f"paper_{position}",
                "arxiv_id": str(row["id"]),
                "rank": rank,
                "score": float(scores[position]),
            }
        )

    return results


# --------------------------------------------------
# 10. Vector search
# --------------------------------------------------


def vector_search(
    query: str, model: SentenceTransformer, index, top_k: int = TOP_K
) -> list[dict]:
    """
    Виконуємо семантичний пошук у Pinecone.
    """

    query_embedding = encode_query(model, query)

    response = index.query(
        vector=query_embedding.tolist(),
        top_k=top_k,
        include_metadata=True,
        include_values=False,
    )

    results = []

    for rank, match in enumerate(response.matches, start=1):
        metadata = match.metadata or {}

        if "arxiv_id" not in metadata:
            raise ValueError(f"Відсутній arxiv_id: {match.id}")

        results.append(
            {
                "id": match.id,
                "arxiv_id": str(metadata["arxiv_id"]),
                "rank": rank,
                "score": float(match.score),
            }
        )

    return results


# --------------------------------------------------
# 11. Reciprocal Rank Fusion
# --------------------------------------------------


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]], k: int = RRF_K, top_k: int = DISPLAY_TOP_K
) -> list[dict]:
    """
    Об'єднуємо ранжовані списки документів
    за допомогою Reciprocal Rank Fusion.

    RRF(d) = sum(1 / (k + rank(d)))
    """

    if k < 0:
        raise ValueError("Параметр k не може бути від'ємним.")

    fused_scores = {}
    document_ids = {}

    for ranked_list in ranked_lists:
        seen_documents = set()

        for rank, document in enumerate(ranked_list, start=1):
            # Використовуємо стабільний arXiv ID
            doc_id = document["arxiv_id"]

            if doc_id in seen_documents:
                continue

            seen_documents.add(doc_id)

            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0.0

            fused_scores[doc_id] += 1 / (k + rank)

            document_ids[doc_id] = document["id"]

    # Сортуємо документи за RRF score
    sorted_documents = sorted(
        fused_scores.items(), key=lambda item: (-item[1], item[0])
    )

    results = []

    for rank, (doc_id, score) in enumerate(sorted_documents[:top_k], start=1):
        results.append(
            {
                "id": document_ids[doc_id],
                "arxiv_id": doc_id,
                "rank": rank,
                "score": float(score),
            }
        )

    return results


# --------------------------------------------------
# 12. Hybrid search
# --------------------------------------------------


def hybrid_search(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = RRF_K,
    top_k: int = DISPLAY_TOP_K,
) -> list[dict]:
    """
    Виконуємо гібридне ранжування
    результатів BM25 та Vector Search.
    """

    return reciprocal_rank_fusion(
        ranked_lists=[bm25_results, vector_results], k=k, top_k=top_k
    )


# --------------------------------------------------
# 13. Validate search results
# --------------------------------------------------


def validate_vector_results(results: list[dict], df: pd.DataFrame) -> None:
    """
    Перевіряємо відповідність Pinecone ID
    локальному датасету.
    """

    for result in results:
        match = re.fullmatch(r"paper_(\d+)", result["id"])

        if match is None:
            raise ValueError(f"Некоректний Vector ID: {result['id']}")

        position = int(match.group(1))

        if position >= len(df):
            raise ValueError("Vector ID виходить за межі датасету.")

        local_arxiv_id = str(df.iloc[position]["id"])

        if local_arxiv_id != result["arxiv_id"]:
            raise ValueError(
                "Порядок статей у Pinecone "
                "не відповідає локальному датасету. "
                "Перевірте результати 02_embed.py "
                "та 03_load_to_pinecone.py."
            )


# --------------------------------------------------
# 14. Print search results
# --------------------------------------------------


def print_results(
    results: list[dict],
    papers_by_id: pd.DataFrame,
    method: str,
    top_k: int = DISPLAY_TOP_K,
) -> None:
    """
    Виводимо результати пошуку.
    """

    print("\n" + "=" * 70)
    print(method)
    print("=" * 70)

    if not results:
        print("Результатів не знайдено.")
        return

    for result in results[:top_k]:
        row = papers_by_id.loc[result["arxiv_id"]]

        print("\n" + "-" * 70)

        print(f"Rank: {result['rank']}")
        print(f"Vector ID: {result['id']}")
        print(f"arXiv ID: {result['arxiv_id']}")
        print(f"Score: {result['score']:.6f}")

        print(f"Title: {row['title']}")
        print(f"Authors: {str(row['authors'])[:200]}")
        print(f"Category: {row['category']}")
        print(f"Year: {row['year']}")
        print(f"Abstract: {str(row['abstract'])[:400]}")


# --------------------------------------------------
# 15. Compare search methods
# --------------------------------------------------


def compare_search_results(
    bm25_results: list[dict], vector_results: list[dict], hybrid_results: list[dict]
) -> None:
    """
    Порівнюємо топ-5 трьох методів.
    """

    bm25_top = {document["arxiv_id"] for document in bm25_results[:DISPLAY_TOP_K]}

    vector_top = {document["arxiv_id"] for document in vector_results[:DISPLAY_TOP_K]}

    hybrid_top = {document["arxiv_id"] for document in hybrid_results[:DISPLAY_TOP_K]}

    common_bm25_vector = bm25_top & vector_top

    common_bm25_hybrid = bm25_top & hybrid_top

    common_vector_hybrid = vector_top & hybrid_top

    common_all = bm25_top & vector_top & hybrid_top

    # Документи, яких немає в топ-5
    # жодного окремого методу
    new_hybrid_documents = hybrid_top - (bm25_top | vector_top)

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ МЕТОДІВ ПОШУКУ")
    print("=" * 70)

    print(f"Спільних BM25 / Vector: {len(common_bm25_vector)}")

    print(f"Спільних BM25 / Hybrid: {len(common_bm25_hybrid)}")

    print(f"Спільних Vector / Hybrid: {len(common_vector_hybrid)}")

    print(f"Спільних для всіх методів: {len(common_all)}")

    print(f"Нових документів у Hybrid Top-5: {len(new_hybrid_documents)}")

    print("Нові arXiv ID:", sorted(new_hybrid_documents))

    # Позиції документів у початкових списках
    bm25_ranks = {document["arxiv_id"]: document["rank"] for document in bm25_results}

    vector_ranks = {
        document["arxiv_id"]: document["rank"] for document in vector_results
    }

    comparison = []

    for document in hybrid_results:
        doc_id = document["arxiv_id"]

        comparison.append(
            {
                "Hybrid Rank": document["rank"],
                "arXiv ID": doc_id,
                "BM25 Rank": bm25_ranks.get(doc_id, "-"),
                "Vector Rank": vector_ranks.get(doc_id, "-"),
                "RRF Score": round(document["score"], 6),
            }
        )

    print("\nПозиції документів у різних рейтингах:")

    if comparison:
        print(pd.DataFrame(comparison).to_string(index=False))


# --------------------------------------------------
# 16. Compare RRF parameters
# --------------------------------------------------


def compare_rrf_parameters(
    bm25_results: list[dict], vector_results: list[dict]
) -> None:
    """
    Порівнюємо вплив k=60 та k=1
    на результати гібридного пошуку.
    """

    results_k60 = hybrid_search(bm25_results, vector_results, k=RRF_K)

    results_k1 = hybrid_search(bm25_results, vector_results, k=ALTERNATIVE_RRF_K)

    ids_k60 = [document["arxiv_id"] for document in results_k60]

    ids_k1 = [document["arxiv_id"] for document in results_k1]

    common_documents = set(ids_k60) & set(ids_k1)

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ RRF: k=60 VS k=1")
    print("=" * 70)

    comparison = []

    for position in range(max(len(results_k60), len(results_k1))):
        doc60 = results_k60[position] if position < len(results_k60) else {}

        doc1 = results_k1[position] if position < len(results_k1) else {}

        comparison.append(
            {
                "Rank": position + 1,
                "k=60 ID": doc60.get("arxiv_id", "-"),
                "k=60 Score": round(doc60["score"], 6) if doc60 else "-",
                "k=1 ID": doc1.get("arxiv_id", "-"),
                "k=1 Score": round(doc1["score"], 6) if doc1 else "-",
            }
        )

    if comparison:
        print(pd.DataFrame(comparison).to_string(index=False))

    print(f"\nСпільних документів: {len(common_documents)}/{DISPLAY_TOP_K}")

    print(f"Однаковий склад топ-5: {set(ids_k60) == set(ids_k1)}")

    print(f"Ідентичний порядок: {ids_k60 == ids_k1}")

    print("Документи тільки для k=60:", sorted(set(ids_k60) - set(ids_k1)))

    print("Документи тільки для k=1:", sorted(set(ids_k1) - set(ids_k60)))


# --------------------------------------------------
# 17. Run search experiments
# --------------------------------------------------


def run_search_experiments(
    df: pd.DataFrame, bm25: BM25Okapi, model: SentenceTransformer, index
) -> None:
    """
    Виконуємо три тестові запити
    для всіх методів пошуку.
    """

    papers_by_id = df.assign(id=df["id"].astype(str)).set_index("id")

    for query_number, query in enumerate(TEST_QUERIES, start=1):
        print("\n" + "=" * 70)
        print(f"ТЕСТОВИЙ ЗАПИТ #{query_number}")
        print("=" * 70)

        print(f"\nQuery: {query}")

        # 1. BM25 Top-10
        bm25_results = bm25_search(query, bm25, df, top_k=TOP_K)

        # 2. Vector Search Top-10
        vector_results = vector_search(query, model, index, top_k=TOP_K)

        validate_vector_results(vector_results, df)

        # 3. Hybrid Search Top-5
        hybrid_results = hybrid_search(
            bm25_results, vector_results, k=RRF_K, top_k=DISPLAY_TOP_K
        )

        # 4. Виводимо результати
        print_results(bm25_results, papers_by_id, "BM25 SEARCH — TOP-5")

        print_results(vector_results, papers_by_id, "VECTOR SEARCH — TOP-5")

        print_results(
            hybrid_results, papers_by_id, f"HYBRID SEARCH — TOP-5 (RRF k={RRF_K})"
        )

        # 5. Порівнюємо методи
        compare_search_results(bm25_results, vector_results, hybrid_results)

        # 6. Порівнюємо параметри RRF
        compare_rrf_parameters(bm25_results, vector_results)


# --------------------------------------------------
# 18. Main function
# --------------------------------------------------


def main() -> None:

    print("=" * 70)
    print("ARXIV HYBRID SEARCH: BM25 + VECTOR + RRF")
    print("=" * 70)

    # 1. Завантажуємо датасет
    df = load_data()

    # 2. Створюємо локальний BM25-індекс
    bm25 = build_bm25_index(df)

    # 3. Підключаємося до Pinecone
    index = initialize_pinecone()

    stats = index.describe_index_stats()

    if stats.total_vector_count != len(df):
        raise ValueError(
            "Кількість векторів у Pinecone не відповідає кількості статей."
        )

    # 4. Визначаємо пристрій
    device = get_device()

    # 5. Завантажуємо модель
    model = load_model(device)

    # 6. Виконуємо пошукові експерименти
    run_search_experiments(df, bm25, model, index)

    print("\n" + "=" * 70)
    print("HYBRID SEARCH EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
