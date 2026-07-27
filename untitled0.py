import pandas as pd
import time
import urllib.parse
from selenium import webdriver
from selenium.webdriver.common.by import By

# Load Excel
df = pd.read_excel("contacts.xlsx")

# Open WhatsApp Web
driver = webdriver.Chrome()
driver.get("https://web.whatsapp.com")
input("Scan QR code and press Enter...")

for index, row in df.iterrows():
    name = row["Name"]
    number = str(row["Number"])

    message = f"Hello {name}, this is a pre-written broadcast message."
    encoded_message = urllib.parse.quote(message)

    url = f"https://web.whatsapp.com/send?phone={number}&text={encoded_message}"
    driver.get(url)

    time.sleep(10)

    try:
        send_button = driver.find_element(By.XPATH, '//button[@aria-label="Send"]')
        send_button.click()
        print(f"Sent to {name}")
        time.sleep(5)
    except:
        print(f"Failed for {name}")
        continue

driver.quit()
