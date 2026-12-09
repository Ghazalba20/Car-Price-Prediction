# region Import Libraries
# pip install selenium bs4 pandas

import os
import re
import time
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
# endregion

# region part 1 selenium
url = "https://bama.ir/car/peugeot-206"

options = webdriver.ChromeOptions()
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.add_argument("--start-maximized")

driver = webdriver.Chrome(options=options)
driver.get(url)
time.sleep(5)
# endregion

# region part 2 scroll + parse
digits_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٬", "01234567890123456789,")


def norm(text):
    return text.translate(digits_map)


def to_int(s):
    s = re.sub(r"[^\d]", "", s)
    return int(s) if s else None


def parse_article(article):
    a = article.find("a", href=re.compile(r"/car/detail-"))
    if a is None:
        return None
    link = a["href"]
    if not link.startswith("http"):
        link = "https://bama.ir" + link

    lines = [l.strip() for l in article.get_text("\n").split("\n") if l.strip()]
    if not lines:
        return None
    name = lines[0]
    full = norm(" ".join(lines))

    # سال و کارکرد:  "1386 . کارکرد 330,000 کیلومتر"
    year = mileage = None
    m = re.search(r"((?:13|14)\d{2})\D{0,5}کارکرد\s*([\d,]+)", full)
    if m:
        year = int(m.group(1))
        mileage = to_int(m.group(2))
    else:
        m = re.search(r"((?:13|14)\d{2})", full)
        if m:
            year = int(m.group(1))
        if re.search(r"کارکرد\s*صفر|صفر\s*کیلومتر", full):
            mileage = 0

    # قیمت:  "1,400,000,000 تومان"
    price = None
    m = re.search(r"([\d,]{5,})\s*تومان", full)
    if m:
        price = to_int(m.group(1))

    # شهر: آخرین خطی که "،" دارد و خط اول (نام) نیست
    city = None
    for l in reversed(lines[1:]):
        if "،" in l and "تومان" not in l and "کارکرد" not in l:
            city = l.split("،")[0].strip()
            break

    return link, {"Name": name, "Year": year, "Mileage": mileage,
                  "Price": price, "City": city, "Car_Model": "206", "Link": link}


def collect():
    soup = BeautifulSoup(driver.page_source, "html.parser")
    for article in soup.find_all("article"):
        res = parse_article(article)
        if res and res[0] not in ads:
            ads[res[0]] = res[1]


ads = {}
last_height = 0
stuck = 0

for i in range(3000):
    collect()

    # قدم‌به‌قدم اسکرول (برای لیست virtualized)
    driver.execute_script("window.scrollBy(0, 600);")
    time.sleep(1)

    # دکمه "بیشتر" اگر بود
    buttons = driver.find_elements("xpath", "//button[contains(., 'بیشتر')]")
    if buttons:
        try:
            driver.execute_script("arguments[0].click();", buttons[0])
            time.sleep(2)
        except Exception:
            pass

    at_bottom = driver.execute_script(
        "return window.innerHeight + window.scrollY >= document.body.scrollHeight - 5;")
    new_height = driver.execute_script("return document.body.scrollHeight;")

    if at_bottom and new_height == last_height:
        stuck += 1
        time.sleep(2)   # فرصت برای لود شدن آگهی‌های جدید
    else:
        stuck = 0
    last_height = new_height

    if i % 10 == 0:
        print(f"step {i}: total ads = {len(ads)}")

    if stuck >= 4:
        break

collect()
print("Final ads:", len(ads))
driver.quit()
# endregion

# region dataframe
auto_clear = pd.DataFrame(list(ads.values()))
print(auto_clear.head(10).to_string())   # قبل از فیلتر ببین داده درست خوانده شده

auto_clear = auto_clear.dropna(subset=["Name"])
auto_clear = auto_clear[auto_clear["Price"].notna() & (auto_clear["Price"] > 10_000_000)]

for col in ["Price", "Mileage", "Year"]:
    auto_clear[col] = auto_clear[col].astype("Int64")

print(auto_clear.to_string())
print("Total:", len(auto_clear))

csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bama_2066.csv")
auto_clear.to_csv(csv_path, index=False, encoding="utf-8-sig")
print("Saved to:", csv_path)
# endregion