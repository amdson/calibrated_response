"""One-off yes/no questions about 1 Nov - 15 Dec 2026, written BEFORE any outcome was looked up.

The window starts after the training cutoff of the forecasting models (Oct 2026
or earlier).  Price thresholds are mechanical functions of the 30 Oct close.
``QUESTIONS``: name -> (topic, text, resolver).  Resolvers starting with
"px"/"wx"/"nfl"/"nba" are computed from public data by ``month_resolve.py``;
"manual" ones are annotated by hand, with a source, in ``month_answers.json``.
"""
START, END, ASOF = "2026-11-01", "2026-12-15", "2026-10-30"
Q = {}


def q(name, topic, text, *res):
    assert name not in Q, name
    Q[name] = (topic, text, res or ("manual",))


# ---- markets: closing price on 15 Dec 2026 against the 30 Oct 2026 close ({p} is filled in with that close)
UP = {"sp500": ("^GSPC", "The S&P 500"), "nasdaq": ("^IXIC", "The Nasdaq Composite"), "russell": ("^RUT", "The Russell 2000"),
      "nikkei": ("^N225", "The Nikkei 225"), "stoxx50": ("^STOXX50E", "The Euro Stoxx 50"), "ftse": ("^FTSE", "The FTSE 100"), "hangseng": ("^HSI", "The Hang Seng"),
      "gold": ("GC=F", "Gold (front future)"), "silver": ("SI=F", "Silver (front future)"), "oil": ("CL=F", "WTI crude oil (front future)"),
      "natgas": ("NG=F", "US natural gas (front future)"), "copper": ("HG=F", "Copper (front future)"), "btc": ("BTC-USD", "Bitcoin"), "eth": ("ETH-USD", "Ether"),
      "eurusd": ("EURUSD=X", "The euro against the US dollar"), "usdjpy": ("JPY=X", "The US dollar against the yen"),
      "nvda": ("NVDA", "Nvidia"), "aapl": ("AAPL", "Apple"), "msft": ("MSFT", "Microsoft"), "googl": ("GOOGL", "Alphabet"), "amzn": ("AMZN", "Amazon"),
      "meta": ("META", "Meta"), "tsla": ("TSLA", "Tesla"), "amd": ("AMD", "AMD"), "intc": ("INTC", "Intel"), "jpm": ("JPM", "JPMorgan"), "xom": ("XOM", "ExxonMobil"),
      "lly": ("LLY", "Eli Lilly"), "unh": ("UNH", "UnitedHealth"), "ba": ("BA", "Boeing"), "wmt": ("WMT", "Walmart"), "dis": ("DIS", "Disney"),
      "coin": ("COIN", "Coinbase"), "pltr": ("PLTR", "Palantir"), "dal": ("DAL", "Delta Air Lines"), "tlt": ("TLT", "TLT (long US Treasury bond ETF)"),
      "hyg": ("HYG", "HYG (US high-yield bond ETF)"), "xle": ("XLE", "XLE (US energy stock ETF)"), "xlu": ("XLU", "XLU (US utilities ETF)"),
      "itb": ("ITB", "ITB (US homebuilder ETF)"), "kre": ("KRE", "KRE (US regional bank ETF)")}
for k, (t, label) in UP.items():
    q(k + "_up", "markets", label + " closes on 15 Dec 2026 above its 30 Oct 2026 close of {p}", "px", t, "last>", 1.0)
q("sp500_up5", "markets", "The S&P 500 closes on 15 Dec 2026 more than 5% above its 30 Oct close of {p}", "px", "^GSPC", "last>", 1.05)
q("sp500_dip5", "markets", "On at least one day from 1 Nov to 15 Dec 2026 the S&P 500 closes more than 5% below its 30 Oct close of {p}", "px", "^GSPC", "min<", 0.95)
q("vix_above25", "markets", "The VIX closes above 25 on at least one day from 1 Nov to 15 Dec 2026 (30 Oct close: {p})", "px", "^VIX", "max>abs", 25.)
q("vix_low", "markets", "The VIX closes below 16 on 15 Dec 2026 (30 Oct close: {p})", "px", "^VIX", "last<abs", 16.)
q("yield10_above5", "markets", "The US 10-year Treasury yield is above 5.00% at the close on 15 Dec 2026 (30 Oct: {p}%)", "px", "^TNX", "last>abs", 5.0)
q("yield10_below47", "markets", "The US 10-year Treasury yield is below 4.70% at the close on 15 Dec 2026 (30 Oct: {p}%)", "px", "^TNX", "last<abs", 4.7)
q("oil_up8", "markets", "WTI crude (front future) closes on 15 Dec 2026 more than 8% above its 30 Oct close of {p}", "px", "CL=F", "last>", 1.08)
q("oil_down10", "markets", "WTI crude (front future) closes on 15 Dec 2026 more than 10% below its 30 Oct close of {p}", "px", "CL=F", "last<", 0.90)
q("btc_up15", "markets", "Bitcoin closes on 15 Dec 2026 more than 15% above its 30 Oct close of {p}", "px", "BTC-USD", "last>", 1.15)
q("btc_dip15", "markets", "On at least one day from 1 Nov to 15 Dec 2026 Bitcoin closes more than 15% below its 30 Oct close of {p}", "px", "BTC-USD", "min<", 0.85)
q("gold_up5", "markets", "Gold (front future) closes on 15 Dec 2026 more than 5% above its 30 Oct close of {p}", "px", "GC=F", "last>", 1.05)
q("nvda_up10", "markets", "Nvidia closes on 15 Dec 2026 more than 10% above its 30 Oct close of {p}", "px", "NVDA", "last>", 1.10)
q("tsla_up10", "markets", "Tesla closes on 15 Dec 2026 more than 10% above its 30 Oct close of {p}", "px", "TSLA", "last>", 1.10)
q("natgas_up20", "markets", "US natural gas (front future) closes on 15 Dec 2026 more than 20% above its 30 Oct close of {p}", "px", "NG=F", "last>", 1.20)

# ---- economy
q("fed_cut_dec", "economy", "The Federal Reserve lowers its target range at the 8-9 December 2026 meeting")
q("fed_hike_dec", "economy", "The Federal Reserve raises its target range at the 8-9 December 2026 meeting")
q("cpi_nov_higher", "economy", "US 12-month CPI inflation (all items) for November 2026, as first published, is higher than the figure for October 2026")
q("cpi_oct_higher", "economy", "US 12-month CPI inflation (all items) for October 2026, as first published, is higher than the figure for September 2026")
q("unemp_nov_higher", "economy", "The US unemployment rate for November 2026, as first published, is higher than the rate first published for October 2026")
q("payrolls_nov_50k", "economy", "US nonfarm payrolls growth for November 2026, as first published, is above +50,000")
q("payrolls_nov_negative", "economy", "US nonfarm payrolls growth for November 2026, as first published, is negative")
q("boe_cut_nov", "economy", "The Bank of England cuts Bank Rate at its November 2026 meeting")
q("gasoline_lower", "economy", "The US average regular gasoline price (EIA weekly survey) for 14 Dec 2026 is lower than for 2 Nov 2026")

# ---- US midterm elections, 3 Nov 2026 (final or generally called results as of 15 Dec)
q("dem_house", "midterms", "Democrats win a majority (218+) of US House seats in the 3 Nov 2026 election")
q("dem_house_230", "midterms", "Democrats win 230 or more US House seats in the 3 Nov 2026 election")
q("dem_house_240", "midterms", "Democrats win 240 or more US House seats in the 3 Nov 2026 election")
q("dem_senate_49", "midterms", "After the 2026 elections Democrats (with allied independents) hold 49 or more US Senate seats (they held 47 before)")
q("dem_senate_51", "midterms", "After the 2026 elections Democrats (with allied independents) hold 51 or more US Senate seats")
q("house_popvote_d6", "midterms", "Democrats win the national US House popular vote by 6 percentage points or more")
for st, who in {"NC": "", "ME": "", "OH": "", "TX": "", "IA": "", "AK": "", "GA": "", "MI": "", "NH": "", "MN": "", "FL": ""}.items():
    q("sen_" + st, "midterms", f"The Democratic candidate wins the 2026 US Senate election in {st}")
q("sen_NE_osborn", "midterms", "Independent Dan Osborn wins the 2026 US Senate election in Nebraska")
for st in "GA AZ WI MI NV KS IA OH PA NY FL ME".split():
    q("gov_" + st, "midterms", f"The Democratic candidate wins the 2026 election for governor of {st}")

# ---- weather: Nov 2026 against that city's 1991-2020 November average (ERA5 via Open-Meteo)
CITY = {"nyc": ("New York City", 40.78, -73.97), "chicago": ("Chicago", 41.88, -87.63), "la": ("Los Angeles", 34.05, -118.24), "dallas": ("Dallas", 32.78, -96.80),
        "miami": ("Miami", 25.77, -80.19), "seattle": ("Seattle", 47.61, -122.33), "denver": ("Denver", 39.74, -104.99), "atlanta": ("Atlanta", 33.75, -84.39),
        "boston": ("Boston", 42.36, -71.06), "minneapolis": ("Minneapolis", 44.98, -93.27), "london": ("London", 51.51, -0.13), "paris": ("Paris", 48.86, 2.35),
        "berlin": ("Berlin", 52.52, 13.41), "tokyo": ("Tokyo", 35.68, 139.69), "delhi": ("Delhi", 28.61, 77.21), "sydney": ("Sydney", -33.87, 151.21)}
for c, (label, *_) in CITY.items():
    q("warm_" + c, "weather", f"November 2026 is warmer than the 1991-2020 November average in {label} (mean of daily highs)", "wx", c, "warm")
for c in ("nyc", "chicago", "la", "dallas", "seattle", "atlanta", "london", "paris"):
    q("wet_" + c, "weather", f"November 2026 has more precipitation than the 1991-2020 November average in {CITY[c][0]}", "wx", c, "wet")
q("atl_named_storm", "weather", "At least one new named tropical or subtropical storm forms in the Atlantic from 1 to 30 Nov 2026")
q("elnino_dec", "weather", "NOAA's December 2026 ENSO update says El Nino conditions are present (El Nino Advisory in effect)")

# ---- sport
NFL = {"KC": "Kansas City Chiefs", "PHI": "Philadelphia Eagles", "BUF": "Buffalo Bills", "BAL": "Baltimore Ravens", "DET": "Detroit Lions", "GB": "Green Bay Packers",
       "LAR": "Los Angeles Rams", "SEA": "Seattle Seahawks", "DEN": "Denver Broncos", "NE": "New England Patriots", "DAL": "Dallas Cowboys", "SF": "San Francisco 49ers"}
for t, label in NFL.items():
    q("nfl_" + t, "sport", f"The {label} win at least 60% of their NFL games played from 1 Nov to 15 Dec 2026 (ties count as half a win)", "nfl", t, 0.6)
NBA = {"OKC": "Oklahoma City Thunder", "SA": "San Antonio Spurs", "NY": "New York Knicks", "CLE": "Cleveland Cavaliers", "DEN": "Denver Nuggets", "HOU": "Houston Rockets",
       "LAL": "Los Angeles Lakers", "BOS": "Boston Celtics", "GS": "Golden State Warriors", "DET": "Detroit Pistons"}
for t, label in NBA.items():
    q("nba_" + t, "sport", f"The {label} win at least 60% of their NBA regular-season games played from 1 Nov to 15 Dec 2026", "nba", t, 0.6)
q("f1_mercedes_abudhabi", "sport", "A Mercedes driver wins the 2026 Abu Dhabi Grand Prix")
q("f1_mercedes_vegas", "sport", "A Mercedes driver wins the 2026 Las Vegas Grand Prix")
q("f1_antonelli_champion", "sport", "Kimi Antonelli is the 2026 Formula 1 drivers' champion")
q("epl_arsenal_top", "sport", "Arsenal are top of the Premier League table at the end of 15 Dec 2026")
q("epl_mancity_top", "sport", "Manchester City are top of the Premier League table at the end of 15 Dec 2026")
q("cfp_sec_top", "sport", "The No. 1 seed in the 2026-27 College Football Playoff (bracket announced 6 Dec) is an SEC team")
q("cfp_bigten_top", "sport", "The No. 1 seed in the 2026-27 College Football Playoff (bracket announced 6 Dec) is a Big Ten team")
q("heisman_qb", "sport", "The 2026 Heisman Trophy winner is a quarterback")

# ---- culture, technology, world
q("hunger_games_100m", "culture", "'The Hunger Games: Sunrise on the Reaping' opens to $100 million or more in its first US/Canada weekend")
q("hexed_40m", "culture", "Disney's 'Hexed' takes $40 million or more in its first US/Canada Friday-Sunday weekend")
q("focker_40m", "culture", "'Focker In-Law' takes $40 million or more in its first US/Canada Friday-Sunday weekend")
q("cat_in_hat_50m", "culture", "'The Cat in the Hat' (2026) takes $50 million or more in its first US/Canada Friday-Sunday weekend")
q("mariah_no1", "culture", "'All I Want for Christmas Is You' is No. 1 on the Billboard Hot 100 dated 12 Dec 2026")
q("time_poy_single", "culture", "Time magazine's 2026 Person of the Year is one named individual (not a group, concept or thing)")
q("starship_launch", "world", "SpaceX launches at least one Starship from 1 Nov to 15 Dec 2026")
q("starship_two", "world", "SpaceX launches at least two Starships from 1 Nov to 15 Dec 2026")
q("ukraine_ceasefire", "world", "A general ceasefire between Russia and Ukraine is in effect on 15 Dec 2026")
q("netanyahu_pm", "world", "Benjamin Netanyahu is prime minister of Israel on 15 Dec 2026 (caretaker counts)")
q("us_shutdown", "world", "A US federal government shutdown (lapse in appropriations) is in effect on at least one day from 1 Nov to 15 Dec 2026")
q("us_strike_iran", "world", "The US military strikes targets on Iranian territory between 1 Nov and 15 Dec 2026")
q("trump_veto", "world", "President Trump vetoes at least one bill between 1 Nov and 15 Dec 2026")
q("scotus_vacancy", "world", "A US Supreme Court justice leaves or announces they will leave the Court between 1 Nov and 15 Dec 2026")
QUESTIONS = Q
