import argparse
import asyncio
import csv
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from multiprocessing import cpu_count

import aiohttp
from bs4 import BeautifulSoup

log_file_handler = logging.FileHandler("lenta_parser.log", mode='a', encoding='utf-8')
log_file_handler.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s", datefmt="%d-%m-%Y %H:%M:%S"
)
log_file_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s @ %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S",
)

logger = logging.getLogger(name="LentaParser")
logger.addHandler(log_file_handler)


class LentaParser:
    # lxml is much faster but error prone
    default_parser = "html.parser"

    # def __init__(self, *, max_workers: int, outfile_name: str, from_date: str, year: str):
    def __init__(self, *, max_workers: int, year: str):
        self._endpoint = "https://lenta.ru/news"

        self._sess = None
        self._connector = None

        self._executor = ProcessPoolExecutor(max_workers=max_workers)

        self._outfile_name = f"lenta-{year}-2.csv"
        self._outfile = None
        self._csv_writer = None
        self.timeouts = aiohttp.ClientTimeout(total=180, connect=60)

        self._n_downloaded = 0
        # self._from_date = datetime.strptime(from_date, "%d.%m.%Y")
        self._year = year

    @property
    def dates_countdown(self):
        date_start = datetime(self._year, 5, 1)
        date_end = datetime(self._year, 12, 31)

        while date_start <= date_end:
            yield date_start.strftime("%Y/%m/%d")
            date_start += timedelta(days=1)

    @property
    def writer(self):
        if self._csv_writer is None:
            self._outfile = open(self._outfile_name, "w", encoding="utf-8", newline="")
            self._csv_writer = csv.DictWriter(
                self._outfile, fieldnames=["date", "url", "title", "text", "topic", "tags"]
            )
            self._csv_writer.writeheader()

        return self._csv_writer

    @property
    def session(self):
        if self._sess is None or self._sess.closed:
            self._connector = aiohttp.TCPConnector(
                use_dns_cache=True, ttl_dns_cache=60 * 60, limit=50
            )
            self._sess = aiohttp.ClientSession(
                connector=self._connector, timeout=self.timeouts
            )

        return self._sess

    async def fetch(self, url: str):
        response = await self.session.get(url, allow_redirects=False)
        response.raise_for_status()
        return await response.text(encoding="utf-8")

    @staticmethod
    def parse_article_html(html: str, publish_date: str):
        doc_tree = BeautifulSoup(html, LentaParser.default_parser)

        title_tag = doc_tree.select_one("h1.topic-body__titles span.topic-body__title")
        title = title_tag.get_text(strip=True) if title_tag else None

        body = doc_tree.select("div.topic-body__content p.topic-body__content-text")
        if not body:
            raise RuntimeError(f"Article body is not found")

        text = " ".join(p.get_text(strip=True) for p in body)

        # Рубрика (например, "Библиотека")
        topic_tag = doc_tree.select_one("a.topic-header__rubric")
        topic = topic_tag.get_text(strip=True) if topic_tag else None

        # Теги (например, "Мнения") — можно несколько, но мы берём активный
        tag_tag = doc_tree.select_one("a.rubric-header__link._active")
        tags = tag_tag.get_text(strip=True) if tag_tag else None

        return {"title": title, "text": text, "topic": topic, "tags": tags, "date": publish_date
                }

    @staticmethod
    def _extract_urls_from_html(html: str):
        doc_tree = BeautifulSoup(html, LentaParser.default_parser)
        links = doc_tree.select("li.archive-page__item._news a.card-full-news._archive")
        return tuple(f"https://lenta.ru{a['href']}" for a in links)

    async def _fetch_all_news_on_page(self, html: str, publish_date: str):
        # Get news URLs from raw html
        loop = asyncio.get_running_loop()
        news_urls = await loop.run_in_executor(
            self._executor, self._extract_urls_from_html, html
        )

        # Fetching news
        tasks = tuple(asyncio.create_task(self.fetch(url)) for url in news_urls)

        fetched_raw_news = dict()

        for i, task in enumerate(tasks):
            try:
                fetch_res = await task
            except aiohttp.ClientResponseError as exc:
                logger.error(f"Cannot fetch {exc.request_info.url}: {exc}")
            except asyncio.TimeoutError:
                logger.exception("Cannot fetch. Timout")
            else:
                fetched_raw_news[news_urls[i]] = fetch_res

        for url, html in fetched_raw_news.items():
            fetched_raw_news[url] = loop.run_in_executor(
                self._executor, self.parse_article_html, html, publish_date
            )

        parsed_news = []

        for url, task in fetched_raw_news.items():
            try:
                parse_res = await task
            except Exception:
                logger.exception(f"Cannot parse {url}")
            else:
                parse_res["url"] = url
                parsed_news.append(parse_res)

        if parsed_news:
            self.writer.writerows(parsed_news)
            self._n_downloaded += len(parsed_news)

        return len(parsed_news)

    async def shutdown(self):
        if self._sess is not None:
            await self._sess.close()

        await asyncio.sleep(0.5)

        if self._outfile is not None:
            self._outfile.close()

        self._executor.shutdown(wait=True)

        logger.info(f"{self._n_downloaded} news saved at {self._outfile_name}")

    async def _producer(self):
        for date in self.dates_countdown:
            page = 1
            while True:
                page_suffix = f"/page/{page}/" if page > 1 else ""
                news_page_url = f"{self._endpoint}/{date}{page_suffix}"

                html = None
                for attempt in range(5):  # максимум 5 попытки
                    try:
                        html = await asyncio.create_task(self.fetch(news_page_url))
                        break
                    except (aiohttp.ClientConnectionError, aiohttp.ClientOSError, asyncio.TimeoutError) as e:
                        logger.warning(f"{news_page_url} failed (attempt {attempt + 1}): {e}")
                        await asyncio.sleep(5)
                    except aiohttp.ClientResponseError as e:
                        logger.error(f"HTTP error on {news_page_url}: {e}")
                        break

                if not html:
                    logger.error(f"Skipping {news_page_url} after retries.")
                    with open("skipped_pages.txt", "a", encoding="utf-8") as skiplog:
                        skiplog.write(f"{news_page_url}\n")
                    break  # переходим к следующей дате

                n_proccessed_news = await self._fetch_all_news_on_page(html, date)
                if n_proccessed_news == 0:
                    logger.info(f"No news found at {news_page_url}")
                    break

                logger.info(
                    f"{news_page_url} processed ({n_proccessed_news} news). "
                    f"{self._n_downloaded} news saved totally."
                )

                # Проверяем, есть ли активная кнопка "Дальше"
                soup = BeautifulSoup(html, LentaParser.default_parser)
                loadmore_links = soup.select("a.loadmore.js-loadmore._two-buttons")

                next_page = None
                for link in loadmore_links:
                    text = link.get_text(strip=True).lower()
                    if "дальше" in text:
                        next_page = link
                        break

                # Проверка: если есть кнопка "Дальше" и она не disabled — продолжаем
                is_disabled = next_page and "_disabled" in next_page["class"] if next_page else True

                if is_disabled:
                    break

                page += 1

            await asyncio.sleep(1)  # между днями


    async def run(self):
        try:
            await self._producer()
        finally:
            await self.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Downloads news from Lenta.Ru")

    # parser.add_argument(
    #     "--outfile", default="lenta-ru-news.csv", help="name of result file"
    # )

    parser.add_argument(
        "--cpu-workers", default=cpu_count(), type=int, help="number of workers"
    )

    parser.add_argument(
        "--from-date",
        default="01.01.2020",
        type=str,
        help="download news from this date. Example: 01.01.2020",
    )

    parser.add_argument(
        "--year",
        type=int,
        required=True,
        help="Год для выгрузки новостей (например, 2020)"
    )

    args = parser.parse_args()

    parser = LentaParser(
        max_workers=args.cpu_workers,
        # outfile_name=args.outfile,
        # from_date=args.from_date,
        year=args.year
    )

    try:
        asyncio.run(parser.run())
    except KeyboardInterrupt:
        asyncio.run(parser.shutdown())
        logger.info("KeyboardInterrupt, exiting...")


if __name__ == "__main__":
    main()
