import hashlib
import logging
import os
import signal
from pathlib import Path

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from movie import SearchLimitReached, find_movies
from media import frames
from rate_limit import RateLimit


LOG = logging.getLogger('moviebot')
HELP = ('🎬 Пришли скриншот фильма или сериала либо короткое видео до 20 МБ.\n'
        'Я подберу название, дату выхода, рейтинг и доступные сервисы просмотра.\n'
        'Для распознавания кадры отправляются Google Gemini. Сведения о фильмах и сериалах — TMDB, '
        'доступность для просмотра — JustWatch. /about')
CREDITS = ('This product uses the TMDB API but is not endorsed or certified by TMDB.\n'
           'Данные о просмотре предоставлены JustWatch.\n'
           'https://www.themoviedb.org')
requests = RateLimit(per_user=3, total=20)
active = set()
MAX_ACTIVE = 2
DEFAULT_REGION = os.environ.get('WATCH_REGION', 'RU').upper()


async def start(update, context):
    region = context.user_data.get('region', DEFAULT_REGION)
    await update.effective_message.reply_text(
        HELP + f'\nРегион просмотра: {region}. Изменить: /region US, /region DE и т. д.')


async def about(update, context):
    logo = Path(__file__).with_name('tmdb-logo.svg')
    with logo.open('rb') as document:
        await update.effective_message.reply_document(document, caption=CREDITS)


async def region_command(update, context):
    region = context.args[0].upper() if len(context.args) == 1 else ''
    if len(region) != 2 or not region.isascii() or not region.isalpha():
        await update.effective_message.reply_text('Укажи двухбуквенный код страны, например /region RU.')
        return
    context.user_data['region'] = region
    await update.effective_message.reply_text(f'Регион просмотра: {region}.')


async def recognize(message, region=DEFAULT_REGION):
    await message.reply_text('🔎 Ищу фильм или сериал…')
    try:
        images = await frames(message)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            movies = await find_movies(client, images, os.environ['GEMINI_API_KEY'].strip(),
                                       os.environ['TMDB_API_TOKEN'].strip(), region)
        if not movies:
            await message.reply_text('Фильм или сериал пока не удалось уверенно определить. '
                                     'Пришли более чёткий кадр или фрагмент с другой сценой.')
            return
        if len(movies) > 1:
            await message.reply_text('Нашлось несколько возможных вариантов. Сравни результаты.')
        for movie in movies:
            buttons = [InlineKeyboardButton('TMDB', url=f'https://www.themoviedb.org/{movie.media_type}/{movie.id}')]
            if movie.watch_url:
                buttons.append(InlineKeyboardButton('Где смотреть', url=movie.watch_url))
            await message.reply_text(movie.message(region), reply_markup=InlineKeyboardMarkup([buttons]),
                                     link_preview_options=LinkPreviewOptions(is_disabled=True))
    except SearchLimitReached as error:
        await message.reply_text(str(error))
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        provider = {
            'generativelanguage.googleapis.com': 'Gemini',
            'api.themoviedb.org': 'TMDB',
        }.get(error.request.url.host, 'Поисковый сервис')
        LOG.warning('%s request failed (HTTP %s)', provider, status)
        if status == 429:
            await message.reply_text(f'{provider}: временно исчерпан лимит запросов. Попробуй позже.')
        elif status in (401, 403):
            await message.reply_text(f'{provider}: доступ к API отклонён. Проверь ключ и доступ API.')
        elif status == 404:
            await message.reply_text(f'{provider}: API или выбранная модель не найдены.')
        elif status == 400:
            await message.reply_text(f'{provider}: отклонён запрос к API. Проверь настройки.')
        else:
            await message.reply_text(f'{provider}: сервис временно недоступен. Попробуй позже.')
    except ValueError as error:
        await message.reply_text(str(error) if type(error) is ValueError else 'Не удалось обработать файл.')
    except (httpx.HTTPError, OSError, TimeoutError, TelegramError) as error:
        LOG.warning('Recognition failed (%s)', type(error).__name__)
        await message.reply_text('Не удалось завершить поиск. Попробуй другое фото или короткий MP4.')

async def handle(update, context):
    message = update.effective_message
    user = update.effective_user
    if not user or user.is_bot:
        return
    if not requests.allow(user.id):
        await message.reply_text('Слишком много запросов. Подожди немного.')
        return
    if user.id in active:
        await message.reply_text('Предыдущее видео или фото ещё обрабатывается.')
        return
    if len(active) >= MAX_ACTIVE:
        await message.reply_text('Сейчас бот занят. Попробуй немного позже.')
        return
    active.add(user.id)
    async def process():
        try:
            await recognize(message, context.user_data.get('region', DEFAULT_REGION))
        finally:
            active.discard(user.id)
    context.application.create_task(process(), update=update)


async def log_error(update, context):
    LOG.error('Telegram update failed (%s)', type(context.error).__name__)


def build_application(token):
    application = Application.builder().token(token).connect_timeout(15).read_timeout(30).build()
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    application.add_handler(CommandHandler('start', start, filters=private))
    application.add_handler(CommandHandler('help', start, filters=private))
    application.add_handler(CommandHandler('about', about, filters=private))
    application.add_handler(CommandHandler('region', region_command, filters=private))
    application.add_handler(MessageHandler(private & (filters.PHOTO | filters.VIDEO | filters.VIDEO_NOTE |
                                                      filters.ANIMATION | filters.Document.ALL), handle))
    application.add_handler(MessageHandler(private & ~filters.COMMAND, start))
    application.add_error_handler(log_error)
    return application


def main():
    token = os.environ.get('TELEGRAM_BOT_TOKEN', '').strip()
    if not token:
        raise SystemExit('Укажи TELEGRAM_BOT_TOKEN в переменных окружения.')
    for key in ('GEMINI_API_KEY', 'TMDB_API_TOKEN'):
        if not os.environ.get(key, '').strip():
            raise SystemExit(f'Укажи {key} в переменных окружения.')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s %(message)s')
    for logger in ('httpx', 'httpcore', 'telegram'):
        logging.getLogger(logger).setLevel(logging.CRITICAL)
    stop_signals = None if os.name == 'nt' else (signal.SIGINT, signal.SIGTERM)
    try:
        application = build_application(token)
        external_url = os.environ.get('RENDER_EXTERNAL_URL', '').rstrip('/')
        if external_url:
            secret = os.environ.get('TELEGRAM_WEBHOOK_SECRET', '').strip()
            if not secret:
                raise SystemExit('Укажи TELEGRAM_WEBHOOK_SECRET в переменных окружения.')
            application.run_webhook(
                listen='0.0.0.0', port=int(os.environ.get('PORT', '10000')),
                url_path='telegram', webhook_url=external_url + '/telegram',
                secret_token=hashlib.sha256(secret.encode()).hexdigest(),
                allowed_updates=['message'], stop_signals=stop_signals, max_connections=10,
                bootstrap_retries=3,
            )
        else:
            application.run_polling(allowed_updates=['message'], stop_signals=stop_signals,
                                    bootstrap_retries=3)
    except TelegramError as error:
        LOG.error('Не удалось подключиться к Telegram (%s).', type(error).__name__)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
