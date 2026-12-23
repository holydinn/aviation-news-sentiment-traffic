import asyncio
import aiohttp
import csv
from bs4 import BeautifulSoup
from datetime import datetime
from aiohttp import ClientTimeout


class AtoParser:
    BASE_URL = "https://aviation21.ru/category/aviacionnye-proisshestviya/page/{page}/"

    def __init__(self, start_page: int):
        self.start_page = start_page
        self.timeout = ClientTimeout(total=60)
        # self.output_file = open("assets/aviation21/novosti-aviacii_news.csv", "w", encoding="utf-8", newline="")
        self.output_file = open("assets/aviation21/aviacionnye-proisshestviya_news.csv", "w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.output_file, fieldnames=["date", "title", "text"])
        self.writer.writeheader()

    async def fetch(self, session, url):
        async with session.get(url) as response:
            response.raise_for_status()
            return await response.text()

    def parse_month_page(self, html: str):
        soup = BeautifulSoup(html, "html.parser")
        results = []

        container = soup.select_one("main.site-main")
        if not container:
            print("Не найден контейнер с классом 'site-main'")
            return results

        for div in container.select("article.post.type-post"):
            try:
                date = div.select_one("time.entry-date").get("datetime")
                date = datetime.fromisoformat(date).strftime('%Y-%m-%d')

                title = div.select_one("h2.page-title").get_text(strip=True, separator=" ")

                content_div = div.select_one("div.entry-content p")
                text = content_div.get_text(separator=" ", strip=True) if content_div else ""

                results.append({"date": date, "title": title, "text": text})
            except Exception as e:
                print("Ошибка при разборе блока новости:", e)

        return results

    async def run(self):
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            for page in range(self.start_page, 28):

                url = self.BASE_URL.format(page=page)
                print(f"Загружаем {url}")
                try:
                    html = await self.fetch(session, url)
                    news = self.parse_month_page(html)
                    self.writer.writerows(news)
                    print(f"✓ {len(news)} новостей сохранено за {page}")
                except Exception as e:
                    print(f"Ошибка при загрузке {url}: {e}")

        self.output_file.close()


if __name__ == "__main__":
    parser = AtoParser(start_page=1)
    asyncio.run(parser.run())
