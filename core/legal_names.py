"""
core/legal_names.py — Brands behind the company names that Indian card statements print.

Public knowledge, not learned from anyone's data. A statement line often names the company that
owns the payment account ("BUNDL TECHNOLOGIES"), which matches nothing in a history of brand
names. The agent (core/agent.py) is told the brand and searches for it too. Extend it freely.
"""
from __future__ import annotations

import re

# A distinctive start of the legal name (letters only, because banks drop spaces) -> brand
LEGAL_NAMES: dict[str, str] = {
    "bundltechnologies": "Swiggy", "swiggyinstamart": "Instamart", "eternallimited": "Zomato",
    "zomatolimited": "Zomato", "blinkcommerce": "Blinkit", "grofersindia": "Blinkit", "kiranakart": "Zepto",
    "zeptomarketplace": "Zepto", "innovativeretail": "BigBasket", "supermarketgrocery": "BigBasket",
    "jubilantfood": "Domino's Pizza", "devyaniinternational": "KFC or Pizza Hut", "sapphirefoods": "KFC or Pizza Hut",
    "hardcastle": "McDonald's", "tatastarbucks": "Starbucks", "coffeedayglobal": "Cafe Coffee Day",
    "sunshineteahouse": "Chaayos", "mountaintrailfoods": "Chai Point", "curefoods": "EatFit",
    "rebelfoods": "Faasos or Behrouz", "anitechnologies": "Ola", "roppentransport": "Rapido",
    "uberindiasystems": "Uber", "ibibogroup": "Goibibo or redBus", "makemytrip": "MakeMyTrip",
    "interglobeaviation": "IndiGo", "oravelstays": "OYO", "bigtreeentertainment": "BookMyShow",
    "pvrinox": "PVR INOX cinemas", "asspl": "Amazon", "amazonseller": "Amazon", "flipkartinternet": "Flipkart",
    "myntradesigns": "Myntra", "fsnecommerce": "Nykaa", "fashnear": "Meesho", "inditextrent": "Zara",
    "hennesmauritz": "H&M", "avenuesupermarts": "DMart", "tatadigital": "Tata Neu", "infinitiretail": "Croma",
    "relianceretail": "Reliance Smart, Trends or Digital", "axeliasolutions": "PharmEasy", "apollopharmac": "Apollo Pharmacy",
    "apollo247": "Apollo 24/7", "1mghealthcare": "Tata 1mg", "netmeds": "Netmeds", "one97communications": "Paytm",
    "dreamplugtechnologies": "CRED", "bhartiairtel": "Airtel", "reliancejio": "Jio",
}


def brand_for(descriptor: str) -> str | None:
    """The brand behind a statement line's company name, if it is a well-known one."""
    letters = re.sub(r"[^a-z0-9]+", "", (descriptor or "").lower())
    return next((brand for legal, brand in LEGAL_NAMES.items() if legal in letters), None)
