# region Import Libraries
# pip install selenium bs4 pandas

import os

import time
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service


# endregion

# region part 1  selenium
url: str = "https://divar.ir/s/iran"

chrome_driver_path = r"C:\Users\Lenovo\PycharmProjects\Project206\chromedriver.exe"
service = Service(chrome_driver_path)
driver = webdriver.Chrome(service=service)
driver.get(url)
time.sleep(3)
driver.maximize_window()
time.sleep(3)

search_xpath = '//*[@id="app"]/header/nav/div[2]/div[2]/div/div/div[1]/form/input'

search_box = driver.find_element(By.XPATH, search_xpath)
search_box.click()
time.sleep(3)
search_box_input = driver.find_element(By.XPATH, search_xpath)
search_box_input.send_keys("پژو 206")
search_box_input.send_keys(Keys.ENTER)
time.sleep(3)

# endregion

# region part 2 scroll + BeautifulSoup
persian_digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹٬،", "0123456789,,")
  


def clean_number(text):
    text = text.translate(persian_digits)
    text = text.replace("کیلومتر", "").replace("تومان", "")
    text = text.replace(",", "").replace("\n", "").replace("\xa0", "").strip()
    try:
        return int(text)
    except ValueError:
        return None  # مثلا "توافقی" یا "صفر"


ads = {}  # key = لینک آگهی  => جلوگیری از تکراری شدن
MAX_SCROLL = 150
no_new = 0

for i in range(MAX_SCROLL):
    # ته صفحه برو
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(2)

    # اگه دکمه "بیشتر" بود کلیک کن
    buttons = driver.find_elements(By.XPATH, "//button[contains(., 'بیشتر')]")
    if buttons:
        try:
            driver.execute_script("arguments[0].click();", buttons[0])
            time.sleep(3)
        except Exception:
            pass

    # آگهی‌هایی که الان توی صفحه‌ست رو بخون
    soup = BeautifulSoup(driver.page_source, "html.parser")
    boxes = soup.find_all("div", class_='widget-col-d2306')
    before = len(ads)

    for box in boxes:
        a = box.find("a", href=True)
        if a is None:
            continue  # تبلیغ یا باکس خالی
        link = a["href"]
        if link in ads:
            continue

        try:
            description = box.find_all("div", {"class": 'kt-post-card__description'})
            mileage = clean_number(description[0].text)
            price = clean_number(description[1].text)
        except IndexError:
            mileage = None
            price = None

        try:
            title = box.find_all("h2", {"class": 'kt-post-card__title'})
            name = title[0].text
        except IndexError:
            name = None

        city = box.find("span", {"class": 'kt-post-card__bottom-description kt-text-truncate'})
        city = city.get_text(strip=True) if city is not None else None

        ads[link] = {"Name": name, "Mileage": mileage, "Price": price,
                     "City": city, "Car_Model": "206", "Link": link}

    print(f"Scroll {i + 1}: total ads = {len(ads)}")

    # اگه ۵ بار پشت سر هم آگهی جدید نیومد، تمومه
    if len(ads) == before:
        no_new += 1
        if no_new >= 5:
            break
    else:
        no_new = 0

driver.quit()

# endregion

# region dataframe
auto_clear = pd.DataFrame(list(ads.values()))

# حذف ردیف‌های بدون عنوان
auto_clear = auto_clear.dropna(subset=["Name"])

# فقط اسم شهر
auto_clear["City"] = auto_clear["City"].str.extract(r"(?:^|\s)در\s+(.+)$")[0]

# حذف قیمت‌های الکی (کمتر از ۱۰ میلیون تومان)
auto_clear = auto_clear[auto_clear["Price"] > 10_000_000]

# عدد صحیح به‌جای اعشاری
auto_clear["Price"] = auto_clear["Price"].astype("Int64")
auto_clear["Mileage"] = auto_clear["Mileage"].astype("Int64")

print(auto_clear.to_string())
print("Total:", len(auto_clear))

# ذخیره کنار خود اسکریپت
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset/Divar_206.csv")
auto_clear.to_csv(csv_path, index=False, encoding="utf-8-sig")
print("Saved to:", csv_path)
# endregion