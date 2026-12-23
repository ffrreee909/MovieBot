# MovieBot

Независимый Telegram-бот для поиска фильмов и сериалов по фото, скриншотам и коротким видео.

- Снимает несколько различных чётких кадров из видео (до 3 минут, до 20 МБ).
- Распознаёт возможные фильмы и сериалы через Gemini и сопоставляет название, год и узнаваемых актёров с TMDB.
- Показывает русское и оригинальное название, дату выхода, рейтинг TMDB по десятибалльной шкале, для сериалов также количество сезонов.
- Получает данные о доступности по стране через JustWatch и показывает ссылку на страницу просмотра в TMDB.
- При слабом совпадении просит прислать другой кадр. Точная сцена не гарантируется.
- Ограничивает частоту запросов и количество одновременно обрабатываемых файлов.

## Запуск

Python 3.11+, установите зависимости:

```shell
pip install -r requirements.txt
```

Переменные окружения:

| Имя | Назначение |
| --- | --- |
| TELEGRAM_BOT_TOKEN | Токен нового MovieBot из BotFather |
| GEMINI_API_KEY | Отдельный ключ Google AI Studio |
| TMDB_API_TOKEN | API Read Access Token из настроек TMDB |
| GEMINI_MODEL | Модель Gemini, по умолчанию gemini-3.8-flash |
| GEMINI_FALLBACK_MODEL | Последняя резервная модель, по умолчанию gemini-3.5-flash-lite (перед ней проверяется Gemini 3.6 Flash) |
| WATCH_REGION | Код страны по умолчанию, RU. Пользователь может изменить командой /region |
| GEMINI_REQUESTS_PER_DAY | Дневной бюджет распознавания одного экземпляра, по умолчанию 20 |

```shell
python bot.py
```

Для запуска в Render используется Docker и webhook Telegram. Настройка в render.yaml,
ключ TELEGRAM_WEBHOOK_SECRET генерируется при создании Blueprint. При ручном создании
сервиса добавьте эту переменную самостоятельно. У бесплатного Render возможны задержки
после простоя, у Gemini возможны ограничения квоты. Ключи хранятся в переменных
окружения, не в Git. Платный тариф не требуется для разработки при наличии бесплатной квоты.

## Источники и обработка данных

Кадры передаются Google Gemini. Рейтинг и сведения о фильмах предоставлены TMDB,
информация о доступности для просмотра — JustWatch через TMDB. Доступность различается
по стране, подписке и времени. Ссылки ведут на каталог с предложениями легальных сервисов.

![TMDB](tmdb-logo.svg)

This product uses the TMDB API but is not endorsed or certified by TMDB.

- [TMDB](https://www.themoviedb.org)
- [TMDB API для некоммерческих проектов](https://developer.themoviedb.org/docs/faq)
- [JustWatch / TMDB Watch Providers](https://developer.themoviedb.org/reference/movie-watch-providers)
- [Gemini API](https://ai.google.dev/gemini-api/docs/pricing)
