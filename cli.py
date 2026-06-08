from __future__ import annotations

import argparse
import os
from pathlib import Path

from data_manager import DataManager
from dataset_path import resolve_usa_cars_dataset_path
from ml_model import LearningModel
from recommender import CarRecommender
from storage import Storage


def beep() -> None:
    try:
        cmd = (
            'powershell -NoProfile -Command "'
            "[System.Media.SystemSounds]::Asterisk.Play(); "
            "Start-Sleep -Milliseconds 120; "
            "[System.Media.SystemSounds]::Exclamation.Play(); "
            "Start-Sleep -Milliseconds 120; "
            "[System.Media.SystemSounds]::Question.Play()"
            '"'
        )
        exit_code = os.system(cmd)
        if exit_code != 0:
            print("\a")
    except Exception:
        print("\a")


def print_rows(rows: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("Ничего не найдено.")
        return
    for idx, row in enumerate(rows, start=1):
        if "reviews_count" in row:
            print(
                f"{idx}. vin={row.get('vin')}, avg_rating={row.get('avg_rating')}, "
                f"reviews_count={row.get('reviews_count')}"
            )
            review_texts = str(row.get("review_texts") or "")
            if review_texts:
                for text in review_texts.split(" || "):
                    print(f"   - {text}")
            continue
        if "runs_count" in row:
            print(
                f"{idx}. query='{row.get('query_text')}', runs={row.get('runs_count')}, "
                f"avg_shown_score={row.get('avg_shown_score')}, last_used_at={row.get('last_used_at')}"
            )
            continue
        extra = ""
        if "compatibility" in row:
            extra = f", compatibility={row['compatibility']}%"
        if "personal_score" in row:
            extra = f", personal_score={row['personal_score']}"
        if "weak_score" in row:
            extra = f", weak_score={row['weak_score']}"
        print(
            f"{idx}. {row.get('brand')} {row.get('model')} ({row.get('year')}), "
            f"price={row.get('price')}, mileage={row.get('mileage')}, vin={row.get('vin')}{extra}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Рекомендательная система по авто.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Путь к CSV датасету (если не задан, выбирается автоматически).",
    )
    parser.add_argument(
        "--db",
        default="app_data/history.sqlite3",
        help="Путь к sqlite базе.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset) if args.dataset else resolve_usa_cars_dataset_path()
    data = DataManager(dataset_path).load()
    storage = Storage(Path(args.db))
    recommender = CarRecommender(data)
    model = LearningModel()

    print(
        "Система готова. Команды: recommend, weak, find, range, review, stats, "
        "qstats, personal, train, exit"
    )
    user_id = input("Введите user_id (например, ivan): ").strip() or "guest"

    while True:
        cmd = input("\nВведите команду: ").strip().lower()
        if cmd == "exit":
            print("Завершение работы.")
            break

        if cmd == "recommend":
            query = input("Текст запроса: ").strip()
            top = recommender.recommend(query, top_n=5)
            rows = recommender.format_rows(top)
            print_rows(rows, f"Топ-5 под запрос: {query}")
            beep()
            query_id = storage.log_query(user_id, query)
            for _, row in top.iterrows():
                storage.log_interaction(query_id, str(row["vin"]), float(row["score"]))

        elif cmd == "weak":
            weak = recommender.weakest(top_n=5)
            print_rows(recommender.format_rows(weak), "Топ слабых авто")

        elif cmd == "find":
            name = input("Введите бренд/модель: ").strip()
            found = recommender.search_by_name(name, limit=10)
            print_rows(recommender.format_rows(found), f"Поиск по имени: {name}")

        elif cmd == "range":
            query = input(
                "Опишите диапазон, например: цена от 5000 до 15000 и год от 2016 до 2020\n> "
            ).strip()
            result = recommender.search_by_range(query_text=query).head(20)
            print_rows(recommender.format_rows(result), "Результат поиска по диапазонам")

        elif cmd == "review":
            vin = input("VIN авто: ").strip().lower()
            rating = int(input("Оценка (1-5): ").strip())
            text = input("Текст отзыва: ").strip()
            storage.add_review(vin, user_id, rating, text)
            print("Отзыв сохранен.")

        elif cmd == "stats":
            stats = storage.reviews_stats()
            print_rows(stats, "Статистика отзывов по авто")

        elif cmd == "qstats":
            qstats = storage.query_stats(limit=10)
            print_rows(qstats, "Статистика по ранее введенным запросам")

        elif cmd == "personal":
            queries = storage.user_queries(user_id)
            res = recommender.recommend_for_user(queries, top_n=5)
            print_rows(recommender.format_rows(res), "Персональные рекомендации")

        elif cmd == "train":
            trained = model.train(data, storage.training_rows())
            if not trained:
                print("Недостаточно данных для обучения (нужно >= 20 взаимодействий).")
                continue
            pred = model.predict_scores(data)
            ranked = data.copy()
            ranked["ml_score"] = pred
            top = ranked.sort_values("ml_score", ascending=False).head(5)
            print_rows(top.to_dict(orient="records"), "Топ-5 по обученной модели")

        else:
            print("Неизвестная команда.")


if __name__ == "__main__":
    main()
