from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

from telegram import Update
from telegram.error import Conflict, NetworkError, TimedOut
from telegram.ext import Application, CommandHandler, ContextTypes

from data_manager import DataManager
from dataset_path import resolve_usa_cars_dataset_path
from ml_model import LearningModel
from recommender import CarRecommender
from storage import Storage

DATASET_PATH = resolve_usa_cars_dataset_path()
data = DataManager(DATASET_PATH).load()
storage = Storage(Path("app_data/history.sqlite3"))
recommender = CarRecommender(data)
ml_model = LearningModel()
CONFIG_PATH = Path("bot_config.json")
EXAMPLE_CONFIG_PATH = Path("bot_config.example.json")

_BOT_CONFIG_CACHE: dict | None = None


def _read_bot_config() -> dict:
    global _BOT_CONFIG_CACHE
    if _BOT_CONFIG_CACHE is not None:
        return _BOT_CONFIG_CACHE

    config_path = CONFIG_PATH if CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH
    if not config_path.exists():
        _BOT_CONFIG_CACHE = {}
        return _BOT_CONFIG_CACHE

    _BOT_CONFIG_CACHE = json.loads(config_path.read_text(encoding="utf-8"))
    return _BOT_CONFIG_CACHE


def _apply_network_env_from_config(cfg: dict) -> None:
    def _set_if_present(key: str, env_name: str) -> None:
        if key not in cfg:
            return
        value = cfg.get(key)
        if value is None or str(value).strip() == "":
            os.environ.pop(env_name, None)
            return
        os.environ[env_name] = str(value).strip()

    _set_if_present("https_proxy", "HTTPS_PROXY")
    _set_if_present("http_proxy", "HTTP_PROXY")
    _set_if_present("all_proxy", "ALL_PROXY")
    _set_if_present("no_proxy", "NO_PROXY")


def format_car_rows(rows: list[dict]) -> str:
    if not rows:
        return "Ничего не найдено."
    chunks: list[str] = []
    for i, row in enumerate(rows, start=1):
        compatibility = row.get("compatibility")
        compatibility_text = f"{compatibility}%" if compatibility is not None else "-"
        chunks.append(
            "\n".join(
                [
                    f"{i}) {row.get('brand', '-')} {row.get('model', '-')}",
                    f"   Год: {row.get('year', '-')}",
                    f"   Цена: {row.get('price', '-')}",
                    f"   Пробег: {row.get('mileage', '-')}",
                    f"   Цвет: {row.get('color', '-')}",
                    f"   VIN: {row.get('vin', '-')}",
                    f"   Совместимость: {compatibility_text}",
                ]
            )
        )
    return "\n".join(chunks)


def _extract_args(text: str, command: str) -> str:
    return text.replace(f"/{command}", "", 1).strip()


def help_text() -> str:
    return (
        "Команды:\n"
        "/recommend <текст>\n"
        "/weak\n"
        "/find <бренд или модель>\n"
        "/range <текст с диапазонами>\n"
        "/review <vin> <1-5> <текст>\n"
        "/stats (или /stats_reviews)\n"
        "/stats_queries\n"
        "/personal\n"
        "/train\n"
        "/help\n"
        "\nПример: /recommend нужен бюджетный ford черный\n"
        "Пример диапазона: /range цена от 5000 до 15000 и год от 2016 до 2020"
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    await update.message.reply_text(help_text())


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await start(update, context)


async def recommend_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    text = update.message.text or ""
    query = _extract_args(text, "recommend")
    if not query:
        await update.message.reply_text("Нужно передать текст запроса после /recommend")
        return
    user_id = str(update.effective_user.id)
    res = recommender.recommend(query, top_n=5)
    query_id = storage.log_query(user_id, query)
    for _, row in res.iterrows():
        storage.log_interaction(query_id, str(row["vin"]), float(row["score"]))
    await update.message.reply_text(format_car_rows(recommender.format_rows(res)))
    explain = "\n".join("- " + x for x in recommender.explain_query(query))
    await update.message.reply_text("Почему такой результат:\n" + explain)


async def weak_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    res = recommender.weakest(top_n=5)
    await update.message.reply_text(format_car_rows(recommender.format_rows(res)))


async def find_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    text = update.message.text or ""
    query = _extract_args(text, "find")
    if not query:
        await update.message.reply_text("Формат: /find <бренд или модель>")
        return
    res = recommender.search_by_name(query, limit=10)
    await update.message.reply_text(format_car_rows(recommender.format_rows(res)))


async def range_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    text = update.message.text or ""
    raw = _extract_args(text, "range")
    if not raw:
        await update.message.reply_text(
            "Формат: /range цена от 5000 до 15000, год от 2016 до 2020"
        )
        return
    res = recommender.search_by_range(query_text=raw).head(10)
    await update.message.reply_text(format_car_rows(recommender.format_rows(res)))


async def review_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    text = update.message.text or ""
    raw = _extract_args(text, "review")
    parts = raw.split(maxsplit=2)
    if len(parts) < 3:
        await update.message.reply_text("Формат: /review <vin> <1-5> <текст>")
        return
    vin, rating_text, review_text = parts[0].lower(), parts[1], parts[2]
    if not rating_text.isdigit() or not (1 <= int(rating_text) <= 5):
        await update.message.reply_text("Оценка должна быть числом от 1 до 5.")
        return
    storage.add_review(vin, str(update.effective_user.id), int(rating_text), review_text)
    await update.message.reply_text("Отзыв сохранен.")


async def stats_reviews_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    stats = storage.reviews_stats()
    if not stats:
        await update.message.reply_text("Пока нет отзывов.")
        return
    lines: list[str] = []
    for i, s in enumerate(stats[:10], start=1):
        reviews_raw = str(s.get("review_texts") or "")
        review_lines = reviews_raw.split(" || ") if reviews_raw else ["(нет текстов)"]
        reviews_block = "\n".join(f"   - {line}" for line in review_lines)
        lines.append(
            "\n".join(
                [
                    f"{i}) VIN: {s['vin']}",
                    f"   Средняя оценка: {s['avg_rating']}",
                    f"   Кол-во отзывов: {s['reviews_count']}",
                    "   Тексты отзывов:",
                    reviews_block,
                ]
            )
        )
    await update.message.reply_text("\n".join(lines))


async def stats_queries_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    stats = storage.query_stats(limit=10)
    if not stats:
        await update.message.reply_text("Пока нет истории запросов.")
        return
    lines = [
        f"{i+1}) '{s['query_text']}' | runs={s['runs_count']} | avg_score={s['avg_shown_score']}"
        for i, s in enumerate(stats)
    ]
    await update.message.reply_text("\n".join(lines))


async def personal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    user_id = str(update.effective_user.id)
    queries = storage.user_queries(user_id)
    res = recommender.recommend_for_user(queries, top_n=5)
    await update.message.reply_text(format_car_rows(recommender.format_rows(res)))


async def train_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    del context
    ok = ml_model.train(data, storage.training_rows())
    if not ok:
        await update.message.reply_text("Недостаточно данных для обучения (нужно >= 20 взаимодействий).")
        return
    pred = ml_model.predict_scores(data)
    ranked = data.copy()
    ranked["ml_score"] = pred
    top = ranked.sort_values("ml_score", ascending=False).head(5).to_dict(orient="records")
    await update.message.reply_text(format_car_rows(top))


async def error_handler(_: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    err = context.error
    if isinstance(err, Conflict):
        print(
            "Telegram Conflict: запущено несколько копий бота. "
            "Оставьте только один процесс telegram_bot.py."
        )
        return
    print(f"Unhandled bot error: {err}")


def load_token() -> str:
    cfg = _read_bot_config()
    token = str(cfg.get("token", "")).strip()
    if token:
        return token
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def main() -> None:
    cfg = _read_bot_config()
    _apply_network_env_from_config(cfg)

    token = load_token()
    if not token or token == "PASTE_YOUR_TELEGRAM_BOT_TOKEN_HERE":
        raise RuntimeError(
            "Токен не найден. Создайте bot_config.json (или заполните bot_config.example.json) "
            "и укажите поле token."
        )
    app = (
        Application.builder()
        .token(token)
        .connect_timeout(30.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(30.0)
        .get_updates_connect_timeout(30.0)
        .get_updates_read_timeout(30.0)
        .get_updates_write_timeout(30.0)
        .get_updates_pool_timeout(30.0)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("recommend", recommend_cmd))
    app.add_handler(CommandHandler("weak", weak_cmd))
    app.add_handler(CommandHandler("find", find_cmd))
    app.add_handler(CommandHandler("range", range_cmd))
    app.add_handler(CommandHandler("review", review_cmd))
    app.add_handler(CommandHandler("stats", stats_reviews_cmd))
    app.add_handler(CommandHandler("stats_reviews", stats_reviews_cmd))
    app.add_handler(CommandHandler("stats_queries", stats_queries_cmd))
    app.add_handler(CommandHandler("personal", personal_cmd))
    app.add_handler(CommandHandler("train", train_cmd))
    app.add_error_handler(error_handler)
    try:
        app.run_polling(drop_pending_updates=True, bootstrap_retries=5)
    except (TimedOut, httpx.ConnectTimeout, httpx.ReadTimeout, NetworkError) as err:
        print(
            "Telegram: не удалось достучаться до API (тайм-аут/сеть).\n"
            "Частые причины: блокировка Telegram, фаервол, корпоративная сеть, "
            "нужен рабочий HTTP(S) прокси или VPN/другой интернет.\n"
            "Проверь в PowerShell: Test-NetConnection api.telegram.org -Port 443\n"
            "Если есть прокси, добавь в bot_config.json поля https_proxy/http_proxy, например: "
            "\"https_proxy\": \"http://127.0.0.1:7890\".\n"
            f"Детали: {type(err).__name__}: {err}"
        )
        raise SystemExit(1) from err


if __name__ == "__main__":
    main()
