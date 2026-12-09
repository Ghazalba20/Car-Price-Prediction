
# region part 1: Import Libraries

import time
import os
import pandas as pd

from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

# endregion


# region part 2: Selenium

url = "https://divar.ir/s/tehran/car/peugeot/206"

# ChromeDriver should be inside the project folder
chrome_driver_path = r"C:\Users\Lenovo\PycharmProjects\Project206\chromedriver.exe"

service = Service(chrome_driver_path)

options = webdriver.ChromeOptions()
options.add_argument("--start-maximized")

driver = webdriver.Chrome(service=service, options=options)

driver.get(url)

wait = WebDriverWait(driver, 20)

try:
    wait.until(
        EC.presence_of_element_located((By.TAG_NAME, "body"))
    )
except TimeoutException:
    print("Page loading failed")

time.sleep(5)

# endregion


# region part 3: Lazy Loading + collect while scrolling

MAX_ADS = 1000          # سقف تعداد آگهی
PATIENCE = 8            # چند بار پشت‌سرهم آگهی جدید نیاید تا متوقف شود

collected = {}          # link -> card (تکراری‌ها خودکار حذف می‌شوند)
unchanged_count = 0


def collect_cards():
    soup = BeautifulSoup(driver.page_source, "html.parser")
    for box in soup.select("div.widget-col-d2306"):
        link_tag = box.find("a", href=lambda x: x and "/v/" in x)
        if link_tag:
            link = link_tag.get("href").split("?")[0]
            if link not in collected:
                collected[link] = box


for i in range(300):
    before = len(collected)

    # اول بخوان، بعد اسکرول کن
    collect_cards()

    # اسکرول پله‌پله تا دستهٔ بعدی لود شود
    for _ in range(4):
        driver.execute_script("window.scrollBy(0, 1200);")
        time.sleep(0.7)
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(2)

    # دکمهٔ «بارگذاری آگهی‌های بیشتر» اگر بود
    try:
        driver.find_element(By.XPATH, "//button[contains(., 'بیشتر')]").click()
        time.sleep(2)
    except Exception:
        pass

    collect_cards()
    print("Scroll:", i + 1, "| Ads:", len(collected))

    unchanged_count = unchanged_count + 1 if len(collected) == before else 0
    if unchanged_count >= PATIENCE or len(collected) >= MAX_ADS:
        break

# endregion


# region part 4: Unique cards

unique_boxes = list(collected.values())
print("Total Ads:", len(unique_boxes))

# endregion


# region part 4: BeautifulSoup

html = driver.page_source
soup = BeautifulSoup(html, "html.parser")

containers = soup.find_all(
    "div",
    class_="post-list__items-container-e44b2"
)

small_boxes = []

for container in containers:

    boxes = container.find_all(
        "div",
        class_="widget-col-d2306"
    )

    small_boxes.extend(boxes)

# Remove duplicate cards
unique_boxes = []
seen_links = set()

for box in small_boxes:

    link_tag = box.find(
        "a",
        href=lambda x: x and "/v/" in x
    )

    if link_tag:
        link = link_tag.get("href")

        if link not in seen_links:
            seen_links.add(link)
            unique_boxes.append(box)

print("Total Ads:", len(unique_boxes))

# endregion


# region part 5: Extract Information

name_list = []
price_list = []
mileage_list = []
city_list = []
car_model_list = []
link_list = []
image_list = []
description_list = []

for box in unique_boxes:

    # Car model
    car_model_list.append("Peugeot 206")

    # Title
    try:
        title = box.find(
            "h2",
            class_="kt-post-card__title"
        )

        name_list.append(
            title.get_text(strip=True) if title else None
        )

    except Exception:
        name_list.append(None)

    # Mileage and Price
    try:
        descriptions = box.find_all(
            "div",
            class_="kt-post-card__description"
        )

        mileage = (
            descriptions[0].get_text(strip=True)
            if len(descriptions) > 0 else None
        )

        price = (
            descriptions[1].get_text(strip=True)
            if len(descriptions) > 1 else None
        )

        mileage_list.append(mileage)
        price_list.append(price)

    except Exception:
        mileage_list.append(None)
        price_list.append(None)

    # City
    try:
        city = box.find(
            "span",
            class_="kt-post-card__bottom-description"
        )

        city_list.append(
            city.get_text(strip=True) if city else None
        )

    except Exception:
        city_list.append(None)

    # Advertisement Link
    try:
        link_tag = box.find(
            "a",
            href=lambda x: x and "/v/" in x
        )

        link = (
            "https://divar.ir" + link_tag["href"]
            if link_tag and link_tag["href"].startswith("/")
            else link_tag["href"] if link_tag else None
        )

        link_list.append(link)

    except Exception:
        link_list.append(None)

    # First Image
    try:
        image = box.find("img")

        if image:
            image_url = (
                image.get("src")
                or image.get("data-src")
                or image.get("data-original")
            )
        else:
            image_url = None

        image_list.append(image_url)

    except Exception:
        image_list.append(None)

    # Full card text
    description_list.append(
        box.get_text(" ", strip=True)
    )

# endregion


# region part 6: DataFrame

CLEAR_AUTO_DF = {

    "Name": name_list,
    "Mileage": mileage_list,
    "Price": price_list,
    "City": city_list,
    "Car_Model": car_model_list,
    "Link": link_list,
    "First_Image": image_list,
    "Description": description_list

}

auto_clear = pd.DataFrame(CLEAR_AUTO_DF)

print(auto_clear.to_string())

auto_clear.to_csv(
    "Divar_206.csv",
    index=False,
    encoding="utf-8-sig"
)

print("CSV file saved successfully!")

# endregion


# region part 7: Close Browser

driver.quit()

# endregion
