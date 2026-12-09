
# region Import Libraries
import re
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By

# endregion

URL = "https://divar.ir/s/tehran/car/peugeot/206"
MAX_ADS = 300  # حداکثر تعداد آگهی (بیشتر = دقت بیشتر ولی زمان بیشتر)
OUT_CSV = "divar_206.csv"

# region helpers
FA = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def to_en(s):
    return s.translate(FA) if s else s


def only_digits(s):
    s = re.sub(r"[^\d]", "", to_en(s or ""))
    return int(s) if s else None


def get_value(lines, label):
    for i, line in enumerate(lines):
        if line.strip() == label and i + 1 < len(lines):
            return lines[i + 1].strip()
    return None


def get_trim(title):
    t = to_en(title).replace(" ", "").replace("\u200c", "").lower()
    if "v8" in t:
        return "V8"
    if "sd" in t or "صندوق" in t:
        return "SD"
    for n in ["6", "5", "3", "2"]:
        if f"تیپ{n}" in t:
            return f"تیپ{n}"
    return "نامشخص"


# endregion

driver = webdriver.Chrome()
driver.maximize_window()
driver.get(URL)
time.sleep(5)

# region collect links
links = set()
same = 0
while len(links) < MAX_ADS and same < 6:
    before = len(links)
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(2)
    try:
        driver.find_element(By.XPATH, "//button[contains(., 'بیشتر')]").click()
        time.sleep(2)
    except Exception:
        pass
    for a in driver.find_elements(By.CSS_SELECTOR, "a[href*='/v/']"):
        href = a.get_attribute("href")
        if href:
            links.add(href.split("?")[0])
    same = same + 1 if len(links) == before else 0
    print("links:", len(links))
links = list(links)[:MAX_ADS]
# endregion

# region scrape each ad
rows = []
for n, link in enumerate(links, 1):
    try:
        driver.get(link)
        time.sleep(2)
        title = driver.find_element(By.TAG_NAME, "h1").text
        lines = driver.find_element(By.TAG_NAME, "body").text.split("\n")
        rows.append({
            "title": title,
            "price": only_digits(get_value(lines, "قیمت")),
            "year": only_digits(get_value(lines, "مدل (سال تولید)")),
            "mileage": only_digits(get_value(lines, "کارکرد")),
            "color": get_value(lines, "رنگ"),
            "body": get_value(lines, "وضعیت بدنه"),
            "gearbox": get_value(lines, "گیربکس"),
            "trim": get_trim(title),
            "link": link,
        })
        print(n, "/", len(links), rows[-1]["title"], rows[-1]["price"])
    except Exception as e:
        print("error:", link, e)
    if n % 20 == 0:
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

driver.quit()
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(df.head().to_string())
print("saved:", OUT_CSV, len(df))
# endregion


