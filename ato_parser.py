import asyncio
import aiohttp
import csv
from bs4 import BeautifulSoup
from datetime import datetime
from aiohttp import ClientTimeout


class AtoParser:
    BASE_URL = "http://www.ato.ru/ato-telegraph/{year}-{month:02d}"

    def __init__(self, start_year: int, start_month: int, end_year: int, end_month: int):
        self.start_year = start_year
        self.start_month = start_month
        self.end_year = end_year
        self.end_month = end_month
        self.timeout = ClientTimeout(total=60)
        self.output_file = open("assets/ato/ato_news.csv", "w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.output_file, fieldnames=["date", "title", "text"])
        self.writer.writeheader()

    async def fetch(self, session, url):
        async with session.get(url) as response:
            response.raise_for_status()
            return await response.text()

    def parse_month_page(self, html: str):
        soup = BeautifulSoup(html, "html.parser")
        results = []

        container = soup.select_one("div.view-content")
        if not container:
            print("Не найден контейнер с классом 'view-content'")
            return results

        for div in container.select("div.views-row"):
            try:
                date = div.select_one("a[id]").get("id").strip("/")  # формат: /2020-02-28-1701
                date = datetime.strptime(date, "%Y-%m-%d-%H%M").strftime("%Y-%m-%d")

                title = div.select_one("div.views-field-field-key span.field-content").get_text(strip=True,
                                                                                                separator=" ")

                content_div = div.select_one("div.views-field-field-description")
                text = content_div.get_text(separator=" ", strip=True) if content_div else ""

                results.append({"date": date, "title": title, "text": text})
            except Exception as e:
                print("Ошибка при разборе блока новости:", e)

        return results

    async def run(self):
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            for year in range(self.start_year, self.end_year + 1):
                for month in range(1, 13):
                    if (year == self.start_year and month < self.start_month) or \
                            (year == self.end_year and month > self.end_month):
                        continue

                    url = self.BASE_URL.format(year=year, month=month)
                    print(f"Загружаем {url}")
                    try:
                        html = await self.fetch(session, url)
                        news = self.parse_month_page(html)
                        self.writer.writerows(news)
                        print(f"✓ {len(news)} новостей сохранено за {year}-{month:02d}")
                    except Exception as e:
                        print(f"Ошибка при загрузке {url}: {e}")

        self.output_file.close()


if __name__ == "__main__":
    parser = AtoParser(start_year=2020, start_month=2, end_year=2025, end_month=4)
    asyncio.run(parser.run())
