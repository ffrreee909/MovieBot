import asyncio
import hashlib
import logging
import os
import signal
from pathlib import Path

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, ReplyKeyboardMarkup
from telegram.error import NetworkError, TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from movie import SearchLimitReached, find_movies
from media import frames, media_type
from rate_limit import RateLimit
from user_stats import UserStats, is_stats_owner, owner_keyboard


LOG = logging.getLogger('moviebot')
HELP = ('🎬 Пришли скриншот фильма или сериала либо короткое видео до 20 МБ.\n'
        'Я подберу название, дату выхода, рейтинг и доступные сервисы просмотра.\n'
        'Для распознавания кадры отправляются Google Gemini и Groq (если подключён). Сведения о фильмах и сериалах — TMDB, '
        'доступность для просмотра — JustWatch. /about')
CREDITS = ('This product uses the TMDB API but is not endorsed or certified by TMDB.\n'
           'Данные о просмотре предоставлены JustWatch.\n'
           'https://www.themoviedb.org')
requests = RateLimit(per_user=3, total=20)
active = set()
jobs = {}
control_limit = RateLimit(per_user=6, total=60)
START_BUTTON = "▶️ Старт"
STOP_BUTTON = "⏹ Стоп"
CONTROL_KEYBOARD = ReplyKeyboardMarkup([[START_BUTTON, STOP_BUTTON]], resize_keyboard=True, is_persistent=True)
MAX_ACTIVE = 2
PHOTO_DEADLINE = 110
VIDEO_DEADLINE = 220
DEFAULT_REGION = os.environ.get('WATCH_REGION', 'RU').upper()


async def reply(message, text, **kwargs):
    if kwargs.get('reply_markup') is CONTROL_KEYBOARD:
        kwargs['reply_markup'] = owner_keyboard(message.chat_id, CONTROL_KEYBOARD)
    try:
        return await message.reply_text(text, **kwargs)
    except NetworkError:
        LOG.warning('Telegram reply failed temporarily; retrying')
        await asyncio.sleep(1)
        return await message.reply_text(text, **kwargs)


async def start(update, context):
    context.user_data['paused'] = False
    if not control_limit.allow(update.effective_user.id):
        return
    if update.effective_message.text == START_BUTTON:
        await reply(update.effective_message, 'Бот активен.', reply_markup=CONTROL_KEYBOARD)
        return
    await show_help(update, context)


async def stop(update, context):
    if not is_stats_owner(update.effective_user.id):
        if control_limit.allow(update.effective_user.id):
            await reply(update.effective_message, 'Эта кнопка доступна владельцу.', reply_markup=CONTROL_KEYBOARD)
        return
    context.user_data['paused'] = True
    task = jobs.get(update.effective_user.id)
    if task is not None and not task.done():
        task.cancel()
    if not control_limit.allow(update.effective_user.id):
        return
    await reply(update.effective_message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                reply_markup=CONTROL_KEYBOARD)


async def show_help(update, context):
    if context.user_data.get('paused'):
        await reply(update.effective_message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                    reply_markup=CONTROL_KEYBOARD)
        return
    LOG.info('Telegram start/help received')
    region = context.user_data.get('region', DEFAULT_REGION)
    await reply(update.effective_message,
        HELP + f'\nРегион просмотра: {region}. Изменить: /region US, /region DE и т. д.',
        reply_markup=CONTROL_KEYBOARD)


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
    try:
        await reply(message, '🔎 Ищу фильм или сериал…')
        images = await frames(message)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            movies = await find_movies(client, images, os.environ['GEMINI_API_KEY'].strip(),
                                       os.environ['TMDB_API_TOKEN'].strip(), region)
        if not movies:
            await reply(message, 'Фильм или сериал пока не удалось уверенно определить. '
                                     'Пришли более чёткий кадр или фрагмент с другой сценой.')
            return
        if len(movies) > 1:
            await reply(message, 'Нашлось несколько возможных вариантов. Сравни результаты.')
        for movie in movies:
            buttons = [InlineKeyboardButton('TMDB', url=f'https://www.themoviedb.org/{movie.media_type}/{movie.id}')]
            if movie.watch_url:
                buttons.append(InlineKeyboardButton('Где смотреть', url=movie.watch_url))
            await reply(message, movie.message(region), reply_markup=InlineKeyboardMarkup([buttons]),
                                     link_preview_options=LinkPreviewOptions(is_disabled=True))
    except SearchLimitReached as error:
        await reply(message, str(error))
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        provider = {
            'generativelanguage.googleapis.com': 'Gemini',
            'api.groq.com': 'Groq',
            'api.themoviedb.org': 'TMDB',
        }.get(error.request.url.host, 'Поисковый сервис')
        LOG.warning('%s request failed (HTTP %s)', provider, status)
        if status == 429:
            await reply(message, f'{provider}: временно исчерпан лимит запросов. Попробуй позже.')
        elif status in (401, 403):
            await reply(message, f'{provider}: доступ к API отклонён. Проверь ключ и доступ API.')
        elif status == 404:
            await reply(message, f'{provider}: API или выбранная модель не найдены.')
        elif status == 400:
            await reply(message, f'{provider}: отклонён запрос к API. Проверь настройки.')
        else:
            await reply(message, f'{provider}: сервис временно недоступен. Попробуй позже.')
    except ValueError as error:
        await reply(message, str(error) if type(error) is ValueError else 'Не удалось обработать файл.')
    except (httpx.HTTPError, OSError, TimeoutError, TelegramError) as error:
        LOG.warning('Recognition failed (%s)', type(error).__name__)
        await reply(message, 'Не удалось завершить поиск. Попробуй другое фото или короткий MP4.')

async def handle(update, context):
    message = update.effective_message
    user = update.effective_user
    if not user or user.is_bot:
        return
    if not requests.allow(user.id):
        await reply(message, 'Слишком много запросов. Подожди немного.')
        return
    if context.user_data.get('paused'):
        await reply(message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                    reply_markup=CONTROL_KEYBOARD)
        return
    if user.id in active:
        await reply(message, 'Предыдущее видео или фото ещё обрабатывается.')
        return
    if len(active) >= MAX_ACTIVE:
        await reply(message, 'Сейчас бот занят. Попробуй немного позже.')
        return
    active.add(user.id)
    _, kind = media_type(message, ('photo', 'video', 'video_note', 'animation'))
    LOG.info('Telegram recognition received (%s)', kind or 'unknown')

    async def process():
        try:
            await asyncio.wait_for(
                recognize(message, context.user_data.get('region', DEFAULT_REGION)),
                timeout=PHOTO_DEADLINE if kind == 'photo' else VIDEO_DEADLINE,
            )
        except TimeoutError:
            LOG.warning('Recognition deadline reached (%s)', kind)
            await reply(message, 'Поиск занял слишком много времени. Попробуй другой кадр или короткое видео.')
        finally:
            LOG.info('Telegram recognition finished (%s)', kind or 'unknown')
    task = context.application.create_task(process(), update=update)
    jobs[user.id] = task

    def release(done):
        if jobs.get(user.id) is done:
            jobs.pop(user.id, None)
            active.discard(user.id)

    task.add_done_callback(release)


async def log_error(update, context):
    LOG.error('Telegram update failed (%s)', type(context.error).__name__)


async def check_telegram_connection(application):
    try:
        info = await application.bot.get_webhook_info(read_timeout=10, connect_timeout=10)
        LOG.info('Telegram connection established; pending updates: %d; webhook configured: %s',
                 info.pending_update_count, bool(info.url))
        if info.last_error_date:
            LOG.info('Telegram reported a previous webhook delivery error')
    except TelegramError as error:
        LOG.warning('Telegram connection check unavailable (%s)', type(error).__name__)


def build_application(token):
    application = (Application.builder().token(token).connect_timeout(15).read_timeout(20)
                   .post_init(check_telegram_connection).build())
    UserStats("MovieBot").install_ptb(application)
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    application.add_handler(CommandHandler('start', start, filters=private))
    application.add_handler(CommandHandler('help', show_help, filters=private))
    application.add_handler(CommandHandler('stop', stop, filters=private))
    application.add_handler(MessageHandler(private & filters.Text([START_BUTTON]), start))
    application.add_handler(MessageHandler(private & filters.Text([STOP_BUTTON]), stop))
    application.add_handler(CommandHandler('about', about, filters=private))
    application.add_handler(CommandHandler('region', region_command, filters=private))
    application.add_handler(MessageHandler(private & (filters.PHOTO | filters.VIDEO | filters.VIDEO_NOTE |
                                                      filters.ANIMATION | filters.Document.ALL), handle))
    application.add_handler(MessageHandler(private & ~filters.COMMAND, show_help))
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
