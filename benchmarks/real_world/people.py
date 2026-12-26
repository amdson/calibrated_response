"""Two "random person" worlds: every variable is a yes/no fact about one adult.

The rows of a real survey are draws from the true joint distribution, so any
marginal, pair, triple or person-level prediction can be scored.  ``nhanes`` is
for tuning; ``gss`` (General Social Survey 2024) is for final tests only.

A fact is ``name: (text, "COLUMN op value", lowest valid code, highest valid code)``;
codes outside the valid range (refused, don't know) become missing.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
Y = (1, 2)                                              # yes / no questions

NHANES = {
    "age65": ("is 65 or older", "RIDAGEYR>=65", 0, 99), "under35": ("is under 35", "RIDAGEYR<35", 0, 99), "age45_64": ("is 45 to 64 years old", "AGEMID==1", 0, 1),
    "female": ("is a woman", "RIAGENDR==2", *Y), "usborn": ("was born in the US", "DMDBORN4==1", *Y), "hispanic": ("is Hispanic", "RIDRETH3<=2", 1, 7),
    "black": ("is non-Hispanic Black", "RIDRETH3==4", 1, 7), "asian": ("is non-Hispanic Asian", "RIDRETH3==6", 1, 7), "white": ("is non-Hispanic white", "RIDRETH3==3", 1, 7),
    "college": ("has a bachelor's degree or more", "DMDEDUC2==5", 1, 5), "no_hs": ("did not finish high school", "DMDEDUC2<=2", 1, 5),
    "married": ("is married or living with a partner", "DMDMARTZ==1", 1, 3), "never_married": ("has never been married (and is not living with a partner)", "DMDMARTZ==3", 1, 3),
    "poor": ("has family income below 130% of the poverty line", "INDFMPIR<1.3", 0, 5), "rich": ("has family income at least 4 times the poverty line", "INDFMPIR>=4", 0, 5),
    "obese": ("has a measured BMI of 30 or more", "BMXBMI>=30", 10, 200), "bmi40": ("has a measured BMI of 40 or more", "BMXBMI>=40", 10, 200), "bmi_under25": ("has a measured BMI under 25", "BMXBMI<25", 10, 200),
    "tall": ("is 178 cm (5ft10) or taller", "BMXHT>=178", 100, 230), "short": ("is shorter than 160 cm (5ft3)", "BMXHT<160", 100, 230),
    "sbp130": ("has a measured systolic blood pressure of 130 or more", "BPXOSY1>=130", 50, 300), "dbp80": ("has a measured diastolic blood pressure of 80 or more", "BPXODI1>=80", 20, 200),
    "pulse80": ("has a resting pulse of 80 or more", "BPXOPLS1>=80", 20, 200), "told_htn": ("has ever been told by a doctor they have high blood pressure", "BPQ020==1", *Y),
    "htn_med": ("currently takes prescribed medicine for high blood pressure", "HTNMED==1", 0, 1), "told_chol": ("has ever been told by a doctor they have high cholesterol", "BPQ080==1", *Y),
    "diabetes": ("has ever been told by a doctor they have diabetes (not borderline)", "DIQ010==1", 1, 3), "a1c65": ("has measured HbA1c of 6.5% or more", "LBXGH>=6.5", 2, 20),
    "tc240": ("has measured total cholesterol of 240 mg/dL or more", "LBXTC>=240", 50, 900), "hdl_low": ("has measured HDL cholesterol under 40 mg/dL", "LBDHDD<40", 5, 250),
    "trig200": ("has measured triglycerides of 200 mg/dL or more", "LBXSTR>=200", 10, 5000), "alt40": ("has measured ALT (liver enzyme) above 40 U/L", "LBXSATSI>40", 1, 1000),
    "uric7": ("has measured uric acid above 7 mg/dL", "LBXSUA>7", 0, 30), "hgb12": ("has measured haemoglobin under 12 g/dL", "LBXHGB<12", 3, 25), "wbc10": ("has a white blood cell count above 10 (thousand per microlitre)", "LBXWBCSI>10", 0, 100),
    "cotinine10": ("has blood cotinine above 10 ng/mL (active nicotine use)", "LBXCOT>10", 0, 5000),
    "smoked100": ("has smoked at least 100 cigarettes in their life", "SMQ020==1", *Y), "smoker": ("currently smokes cigarettes, every day or some days", "SMOKE==1", 0, 1),
    "drinks_weekly": ("drinks alcohol at least once a week", "DRINK==1", 0, 1), "binge_monthly": ("has 4+ (women) or 5+ (men) drinks in one day at least once a month", "BINGE==1", 0, 1),
    "heavy_ever": ("has at some time in life had 4/5 or more drinks almost every day", "HEAVY==1", 0, 1),
    "sleep_short": ("usually sleeps under 7 hours on weekdays or workdays", "SLD012<7", 1, 15), "sleep_in": ("usually sleeps 9 hours or more on weekends or days off", "SLD013>=9", 1, 15),
    "told_sleep": ("has told a doctor they have trouble sleeping", "SLQ050==1", *Y), "snores": ("snores 5 or more nights a week", "SLQ030==3", 0, 3), "stops_breathing": ("snorts, gasps or stops breathing in sleep at least once or twice a week", "SLQ040>=1.5", 0, 3),
    "sleepy": ("feels overly sleepy during the day 5 or more times a month", "SLQ120>=3", 0, 4),
    "feels_down": ("felt down or hopeless on at least several days in the past 2 weeks", "DPQ020>=1", 0, 3), "tired": ("felt tired or had little energy on more than half the days in the past 2 weeks", "DPQ040>=2", 0, 3),
    "phq10": ("has a PHQ-9 depression score of 10 or more", "PHQ>=10", 0, 27),
    "vig_work": ("does vigorous-intensity activity as part of work", "PAQ605==1", *Y), "mod_work": ("does moderate-intensity activity as part of work", "PAQ620==1", *Y), "walks": ("walks or cycles for transport at least 10 minutes in a typical week", "PAQ635==1", *Y),
    "vig_rec": ("does vigorous sports or fitness activity in a typical week", "PAQ650==1", *Y), "mod_rec": ("does moderate sports or fitness activity in a typical week", "PAQ665==1", *Y), "sedentary": ("sits 8 or more hours on a typical day", "PAD680>=480", 0, 1440),
    "asthma": ("has ever been told they have asthma", "MCQ010==1", *Y), "arthritis": ("has ever been told they have arthritis", "MCQ160A==1", *Y), "heart_failure": ("has ever been told they have congestive heart failure", "MCQ160B==1", *Y),
    "chd": ("has ever been told they have coronary heart disease", "MCQ160C==1", *Y), "heart_attack": ("has ever been told they had a heart attack", "MCQ160E==1", *Y), "stroke": ("has ever been told they had a stroke", "MCQ160F==1", *Y),
    "copd": ("has ever been told they have COPD, emphysema or chronic bronchitis", "MCQ160P==1", *Y), "liver": ("has ever been told they have a liver condition", "MCQ160L==1", *Y), "thyroid": ("has ever been told they have a thyroid problem", "MCQ160M==1", *Y),
    "cancer": ("has ever been told they had cancer of any kind", "MCQ220==1", *Y), "gallstones": ("has ever been told they have gallstones", "MCQ550==1", *Y), "transfusion": ("has ever had a blood transfusion", "MCQ092==1", *Y),
    "anemia_treated": ("was treated for anaemia in the past 3 months", "MCQ053==1", *Y), "fam_diabetes": ("has a close blood relative with diabetes", "MCQ300C==1", *Y), "fam_heart": ("has a close blood relative who had a heart attack or angina before 50", "MCQ300A==1", *Y),
    "told_overweight": ("has ever been told by a doctor they were overweight", "MCQ080==1", *Y), "told_exercise": ("was told by a doctor in the past year to exercise more", "MCQ366B==1", *Y), "told_salt": ("was told by a doctor in the past year to cut salt", "MCQ366C==1", *Y),
    "controls_weight": ("is currently controlling or losing weight to lower health risk", "MCQ371A==1", *Y), "weak_kidneys": ("has ever been told they have weak or failing kidneys", "KIQ022==1", *Y), "kidney_stones": ("has ever had kidney stones", "KIQ026==1", *Y),
    "nocturia2": ("usually gets up 2 or more times a night to urinate", "KIQ480>=2", 0, 5), "leaks_cough": ("leaked urine in the past year when coughing, lifting or exercising", "KIQ042==1", *Y),
    "uninsured": ("has no health insurance", "HIQ011==2", *Y), "private_ins": ("has private health insurance", "PRIVATE==1", 0, 1), "medicare": ("is covered by Medicare", "MEDICARE==1", 0, 1), "medicaid": ("is covered by Medicaid", "MEDICAID==1", 0, 1),
    "poor_health": ("rates their own health as fair or poor", "HUQ010>=4", 1, 5), "great_health": ("rates their own health as excellent or very good", "HUQ010<=2", 1, 5), "no_clinic": ("has no usual place to go for health care", "HUQ030==2", 1, 3),
    "no_visits": ("had no health-care visits in the past year", "HUQ051==0", 0, 8), "hospital": ("stayed overnight in a hospital in the past year", "HUQ071==1", *Y), "saw_therapist": ("saw a mental-health professional in the past year", "HUQ090==1", *Y),
    "food_insecure": ("lives in a household with low or very low food security", "FSDHH>=3", 1, 4), "foodstamps_ever": ("lives in a household that has ever received food stamps/SNAP", "FSQ165==1", *Y),
    "working": ("was working at a job or business last week", "OCD150==1", 1, 4), "works45": ("worked 45 or more hours last week", "HOURS>=45", 0, 120),
    "poor_diet": ("rates their own diet as fair or poor", "DBQ700>=4", 1, 5), "great_diet": ("rates their own diet as excellent or very good", "DBQ700<=2", 1, 5), "eats_out5": ("ate 5 or more meals not prepared at home in the past week", "DBD895>=5", 0, 21),
    "frozen_meals": ("ate 4 or more frozen meals or pizzas in the past 30 days", "DBD910>=4", 0, 200), "milk_daily": ("drank milk at least once a day in the past 30 days", "DBQ197==3", 0, 4),
    "poor_teeth": ("rates the health of their teeth and gums as fair or poor", "OHQ845>=4", 1, 5), "dentist_1y": ("saw a dentist within the past year", "OHQ030<=2", 1, 7), "no_dental_access": ("needed dental care in the past year but could not get it", "OHQ770==1", *Y),
    "gum_disease": ("thinks they might have gum disease", "OHQ835==1", *Y), "flosses_daily": ("flossed on all 7 of the past 7 days", "OHQ870==7", 0, 7),
    "thinks_overweight": ("considers themselves overweight", "WHQ030==1", 1, 3), "wants_less": ("would like to weigh less", "WHQ040==2", 1, 3), "lost10": ("weighs at least 10 pounds less than a year ago (self-report)", "WLOSS>=10", -500, 500),
    "gained10": ("weighs at least 10 pounds more than a year ago (self-report)", "WLOSS<=-10", -500, 500), "hiv_test": ("has ever had a blood test for HIV (other than blood donation)", "HSQ590==1", *Y),
    "hearing": ("has at least a little trouble hearing without a hearing aid", "AUQ054>=3", 1, 6), "hepb_vax": ("has had all three doses of hepatitis B vaccine", "IMQ020==1", 1, 3),
}

GD = "confidence in {}: 'a great deal'"
GSS = {
    "age65": ("is 65 or older", "age>=65", 18, 89), "under35": ("is under 35", "age<35", 18, 89), "female": ("is a woman", "sex==2", *Y), "black": ("is Black", "race==2", 1, 3), "hispanic": ("is Hispanic", "hispanic>=2", 1, 50),
    "usborn": ("was born in the US", "born==1", *Y), "college": ("has a bachelor's degree or more", "degree>=3", 0, 4), "no_hs": ("did not finish high school", "degree==0", 0, 4), "mother_college": ("has a mother with 16+ years of schooling", "maeduc>=16", 0, 20), "father_college": ("has a father with 16+ years of schooling", "paeduc>=16", 0, 20),
    "married": ("is married", "marital==1", 1, 5), "divorced": ("is divorced or separated", "DIVSEP==1", 0, 1), "never_married": ("has never been married", "marital==5", 1, 5), "childless": ("has never had children", "childs==0", 0, 8), "kids3": ("has had 3 or more children", "childs>=3", 0, 8), "sibs4": ("has 4 or more siblings", "sibs>=4", 0, 60),
    "fulltime": ("works full time", "wrkstat==1", 1, 8), "retired": ("is retired", "wrkstat==5", 1, 8), "self_employed": ("is or was self-employed in their main job", "wrkslf==1", *Y), "gov_job": ("works or worked for the government", "wrkgovt1==1", *Y), "union": ("belongs to a labour union (self or spouse/partner)", "union1<=3", 1, 4), "unemp10": ("was unemployed and looking for work for a month or more in the last 10 years", "unemp==1", *Y),
    "inc90k": ("has total family income of $90,000 or more", "income16>=22", 1, 26), "inc25k": ("has total family income below $25,000", "income16<=14", 1, 26), "owns_home": ("lives in a home they own or are buying", "dwelown==1", 1, 3),
    "south": ("lives in the South", "region==3", 1, 4), "northeast": ("lives in the Northeast", "region==1", 1, 4), "west": ("lives in the West", "region==4", 1, 4), "big_city": ("lives in a large central city (over 250,000 people)", "xnorcsiz==1", 1, 10), "rural": ("lives in a small town or open country outside metropolitan areas", "xnorcsiz>=7", 1, 10),
    "farm16": ("lived on a farm or in open country at age 16", "res16<=2", 1, 6), "both_parents16": ("lived with both own parents at age 16", "family16==1", 0, 8), "mother_worked": ("had a mother who worked while they were growing up", "mawrkgrw==1", *Y), "poor16": ("says family income was below average at age 16", "incom16<=2", 1, 5), "veteran": ("has served on active duty in the armed forces", "vetyears>=1", 0, 4),
    "democrat": ("is a Democrat (strong or not strong, not leaners)", "partyid<=1", 0, 7), "republican": ("is a Republican (strong or not strong, not leaners)", "REP==1", 0, 1), "pure_ind": ("is independent and leans to neither party", "partyid==3", 0, 7), "voted20": ("says they voted in the 2020 presidential election", "VOTED20==1", 0, 1), "trump20": ("voted for Trump in 2020 (counting non-voters as no)", "TRUMP20==1", 0, 1), "biden20": ("voted for Biden in 2020 (counting non-voters as no)", "BIDEN20==1", 0, 1),
    "liberal": ("calls themselves liberal (slightly to extremely)", "polviews<=3", 1, 7), "conservative": ("calls themselves conservative (slightly to extremely)", "polviews>=5", 1, 7),
    "more_socsec": ("says too little is spent on Social Security", "natsoc==1", 1, 3), "more_childcare": ("says too little is spent on assistance for childcare", "natchld==1", 1, 3), "more_science": ("says too little is spent on supporting scientific research", "natsci==1", 1, 3), "more_altenergy": ("says too little is spent on developing alternative energy", "natenrgy==1", 1, 3), "more_roads": ("says too little is spent on highways and bridges", "natroad==1", 1, 3),
    "redistribute": ("leans towards government reducing income differences (1-3 on a 7-point scale)", "eqwlth<=3", 1, 7), "tax_too_high": ("says their federal income tax is too high", "tax==1", 1, 3), "allow_atheist": ("would allow someone against churches and religion to teach in a college", "colath==4", 4, 5), "allow_racist": ("would allow someone who believes Black people are inferior to teach in a college", "colrac==4", 4, 5), "allow_antius_cleric": ("would allow a Muslim clergyman who preaches hatred of the US to teach in a college", "colmslm==4", 4, 5),
    "death_penalty": ("favours the death penalty for murder", "cappun==1", *Y), "gun_permits": ("favours requiring a police permit to buy a gun", "gunlaw==1", *Y), "abortion_any": ("says abortion should be legal if the woman wants it for any reason", "abany==1", *Y), "teen_pill": ("agrees birth control should be available to 14-16 year olds even if parents disapprove", "pillok<=2", 1, 4), "sex_ed": ("favours sex education in public schools", "sexeduc==1", *Y),
    "premarital_ok": ("says sex before marriage is not wrong at all", "premarsx==4", 1, 4), "affair_wrong": ("says extramarital sex is always wrong", "xmarsex==1", 1, 4), "gay_ok": ("says same-sex sexual relations are not wrong at all", "homosex==4", 1, 4), "gay_wrong": ("says same-sex sexual relations are always wrong", "homosex==1", 1, 4), "ban_porn": ("wants pornography illegal for everyone", "pornlaw==1", 1, 3), "spanking_ok": ("agrees children sometimes need a good hard spanking", "spanking<=2", 1, 4),
    "protestant": ("is Protestant", "relig==1", 1, 13), "catholic": ("is Catholic", "relig==2", 1, 13), "no_religion": ("has no religion", "relig==4", 1, 13), "raised_none": ("was raised in no religion", "relig16==4", 1, 13), "attends_weekly": ("attends religious services nearly every week or more", "attend>=6", 0, 8), "never_attends": ("never attends religious services", "attend==0", 0, 8), "prays_daily": ("prays at least once a day", "pray<=2", 1, 6),
    "god_certain": ("believes in God with no doubts", "god==6", 1, 6), "atheist_agnostic": ("does not believe in God or says there is no way to find out", "god<=2", 1, 6), "born_again": ("has had a 'born again' experience", "reborn==1", *Y), "religious": ("calls themselves very or moderately religious", "relpersn<=2", 1, 4), "spiritual": ("calls themselves very or moderately spiritual", "sprtprsn<=2", 1, 4),
    "very_happy": ("says they are very happy", "happy==1", 1, 3), "not_happy": ("says they are not too happy", "happy==3", 1, 3), "health_excellent": ("rates their own health as excellent", "health==1", 1, 4), "health_poor": ("rates their own health as fair or poor", "health>=3", 1, 4), "life_exciting": ("finds life exciting", "life==1", 1, 3), "mental_dx": ("has ever been diagnosed with a mental-health problem", "diagnosd==1", *Y),
    "conf_banks": ("has " + GD.format("banks and financial institutions"), "confinan==1", 1, 3), "conf_business": ("has " + GD.format("major companies"), "conbus==1", 1, 3), "conf_religion": ("has " + GD.format("organised religion"), "conclerg==1", 1, 3), "conf_education": ("has " + GD.format("education"), "coneduc==1", 1, 3), "noconf_press": ("has 'hardly any' confidence in the press", "conpress==3", 1, 3), "conf_medicine": ("has " + GD.format("medicine"), "conmedic==1", 1, 3),
    "noconf_court": ("has 'hardly any' confidence in the US Supreme Court", "conjudge==3", 1, 3), "conf_science": ("has " + GD.format("the scientific community"), "consci==1", 1, 3), "noconf_congress": ("has 'hardly any' confidence in Congress", "conlegis==3", 1, 3), "conf_military": ("has " + GD.format("the military"), "conarmy==1", 1, 3), "noconf_exec": ("has 'hardly any' confidence in the executive branch", "confed==3", 1, 3),
    "sees_relatives": ("spends a social evening with relatives at least several times a week", "socrel<=2", 1, 7), "sees_neighbours": ("spends a social evening with neighbours at least once a month", "socommun<=4", 1, 7), "sees_friends": ("spends a social evening with friends at least several times a month", "socfrend<=3", 1, 7), "goes_to_bar": ("goes to a bar or tavern at least once a month", "socbar<=4", 1, 7),
    "very_satisfied_job": ("is very satisfied with their work", "satjob==1", 1, 4), "working_class": ("calls themselves lower or working class", "class_<=2", 1, 4), "satisfied_money": ("is pretty well satisfied with their financial situation", "satfin==1", 1, 3), "finances_worse": ("says their finances got worse in the last few years", "finalter==2", 1, 3), "below_avg_income": ("says their family income is below or far below average", "finrela<=2", 1, 5), "better_than_parents": ("says their standard of living is better than their parents' was at the same age", "parsol<=2", 1, 5), "good_life": ("agrees people like them have a good chance of improving their standard of living", "goodlife<=2", 1, 5),
    "police_escape": ("approves of a police officer striking someone trying to escape custody", "polescap==1", *Y), "fears_walking": ("is afraid to walk alone at night near home", "fear==1", *Y), "gun_home": ("has a gun at home", "owngun==1", *Y), "hunts": ("hunts (self or spouse/partner)", "hunt1<=3", 1, 4), "newspaper_daily": ("reads a newspaper every day", "news==1", 1, 5), "tv4h": ("watches 4 or more hours of TV a day", "tvhours>=4", 0, 24),
    "traditional_roles": ("agrees it is better if the man works and the woman takes care of the home", "fefam<=2", 1, 4), "preschool_suffers": ("agrees a preschool child suffers if the mother works", "fepresch<=2", 1, 4), "gov_help_sick": ("leans towards government helping pay medical bills (1-2 on a 5-point scale)", "helpsick<=2", 1, 5), "gov_help_poor": ("leans towards government improving living standards of the poor (1-2 on a 5-point scale)", "helppoor<=2", 1, 5), "gov_does_too_much": ("leans towards 'government is doing too much' (4-5 on a 5-point scale)", "helpnot>=4", 1, 5), "help_black": ("leans towards special government help for Black Americans (1-2 on a 5-point scale)", "helpblk<=2", 1, 5),
    "workway_up": ("agrees Black Americans should overcome prejudice without special favours", "wrkwayup<=2", 1, 5), "fewer_immigrants": ("wants immigration reduced", "letin1a>=4", 1, 5), "immigrants_crime": ("agrees immigrants increase crime rates", "immcrime<=2", 1, 5), "immigrants_jobs": ("agrees immigrants take jobs away from people born in America", "immjobs<=2", 1, 5), "deport": ("says illegal immigrants should be identified and deported", "immfate==3", 1, 3),
    "democracy_ok": ("is very or fairly satisfied with how democracy works in the US", "satdemoc<=2", 1, 4), "disrespected": ("is treated with less courtesy or respect than others at least a few times a month", "disrspct<=3", 1, 6), "threatened": ("is threatened or harassed at least a few times a year", "threaten<=4", 1, 6), "hiv_test": ("has ever been tested for HIV", "hivtest==1", *Y), "lgb": ("is gay, lesbian or bisexual", "sexornt<=2", 1, 3), "vocab8": ("gets 8 or more of 10 words right on a vocabulary test", "wordsum>=8", 0, 10), "no_partner": ("had no sex partner in the past year", "partners==0", 0, 9),
}


@dataclass
class People:
    name: str
    population: str
    names: list
    texts: list
    B: np.ndarray                      # people x facts, 1/0/nan
    w: np.ndarray                      # survey weights, mean 1


def _get(url, path):
    if not os.path.exists(path):
        subprocess.run(["curl", "-sfL", "-m", "120", "-A", "Mozilla/5.0", "-o", path + ".part", url], check=True); os.replace(path + ".part", path)
    return path


def _load_nhanes():
    d = os.path.join(CACHE, "nhanes"); os.makedirs(d, exist_ok=True)
    files = "DEMO DPQ BMX BPXO SLQ PAQ SMQ ALQ DIQ BPQ MCQ HIQ HUQ INQ FSQ OCQ TCHOL HDL GHB CBC DBQ OHQ KIQ_U HSQ WHQ IMQ COT AUQ BIOPRO".split()
    with ThreadPoolExecutor(6) as ex:
        paths = list(ex.map(lambda f: _get(f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_{f}.xpt", os.path.join(d, f"P_{f}.xpt")), files))
    df = None
    for p in paths:
        x = pd.read_sas(p).select_dtypes("number"); x = x[["SEQN"] + [c for c in x.columns if c != "SEQN" and (df is None or c not in df.columns)]]
        df = x if df is None else df.merge(x, on="SEQN", how="left")
    df = df[(df.RIDAGEYR >= 20) & (df.WTMECPRP > 0)].reset_index(drop=True).copy(); df = df.mask(df.abs() < 1e-70, 0)   # SAS zeros
    s = lambda yes, no: np.where(yes, 1., np.where(no, 0., np.nan)); dpq = df[[f"DPQ0{k}0" for k in range(1, 10)]]
    new = {"AGEMID": df.RIDAGEYR.between(45, 64).astype(float), "PHQ": dpq.where(dpq <= 3).sum(axis=1, skipna=False),
           "SMOKE": s(df.SMQ040.isin([1, 2]), (df.SMQ040 == 3) | (df.SMQ020 == 2)), "DRINK": s(df.ALQ121.between(1, 5), (df.ALQ111 == 2) | (df.ALQ121 == 0) | df.ALQ121.between(6, 10)),
           "BINGE": s(df.ALQ142.between(1, 7), (df.ALQ111 == 2) | (df.ALQ121 == 0) | (df.ALQ142 == 0) | df.ALQ142.between(8, 10)), "HEAVY": s(df.ALQ151 == 1, (df.ALQ151 == 2) | (df.ALQ111 == 2)),
           "HTNMED": s(df.BPQ050A == 1, (df.BPQ050A == 2) | (df.BPQ040A == 2) | (df.BPQ020 == 2)), "PRIVATE": s(df.HIQ032A == 1, df.HIQ011.isin([1, 2]) & ~df.HIQ032A.isin([77, 99])),
           "MEDICARE": s(df.HIQ032B == 2, df.HIQ011.isin([1, 2]) & ~df.HIQ032A.isin([77, 99])), "MEDICAID": s(df.HIQ032D == 4, df.HIQ011.isin([1, 2]) & ~df.HIQ032A.isin([77, 99])),
           "HOURS": df.OCQ180.where(df.OCD150 == 1, df.OCD150.isin([2, 3, 4]).map({True: 0., False: np.nan})), "WLOSS": df.WHD050.where(df.WHD050 < 1000) - df.WHD020.where(df.WHD020 < 1000)}
    df = pd.concat([df.drop(columns=[c for c in new if c in df]), pd.DataFrame(new)], axis=1); df["DBD895"] = df.DBD895.replace(5555, 21); df["DBD910"] = df.DBD910.replace(6666, 90)
    return df, df.WTMECPRP.values, "a randomly chosen US adult aged 20 or older, surveyed from 2017 to March 2020"


def _load_gss():
    d = os.path.join(CACHE, "gss"); os.makedirs(d, exist_ok=True)
    z = _get("https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2024_stata.zip", os.path.join(d, "2024_stata.zip"))
    with zipfile.ZipFile(z) as f:
        m = next(n for n in f.namelist() if n.endswith(".dta")); p = os.path.join(d, os.path.basename(m))
        if not os.path.exists(p):
            open(p, "wb").write(f.read(m))
    df = pd.read_stata(p, convert_categoricals=False).rename(columns={"class": "class_"})
    s = lambda yes, no: np.where(yes, 1., np.where(no, 0., np.nan)); no20 = df.vote20.isin([2, 3])
    df = pd.concat([df, pd.DataFrame({"DIVSEP": s(df.marital.isin([3, 4]), df.marital.isin([1, 2, 5])), "REP": s(df.partyid.isin([5, 6]), df.partyid.isin([0, 1, 2, 3, 4, 7])), "VOTED20": s(df.vote20 == 1, no20),
                                     "TRUMP20": s(df.pres20 == 2, no20 | df.pres20.isin([1, 3, 4])), "BIDEN20": s(df.pres20 == 1, no20 | df.pres20.isin([2, 3, 4]))})], axis=1)
    return df, df.wtssnrps_as.values, "a randomly chosen US adult aged 18 or older, surveyed in the 2024 General Social Survey"


def load(name) -> People:
    (df, w, pop), facts = (_load_nhanes(), NHANES) if name == "nhanes" else (_load_gss(), GSS)
    B = np.full((len(df), len(facts)), np.nan)
    for i, (text, rule, lo, hi) in enumerate(facts.values()):
        c, op, v = re.fullmatch(r"(\w+?)(==|<=|>=|<|>)(-?[\d.]+)", rule).groups(); x = df[c].astype(float); x = x.where(x.between(lo, hi))
        B[:, i] = getattr(x, {"==": "eq", "<=": "le", ">=": "ge", "<": "lt", ">": "gt"}[op])(float(v)).astype(float).where(x.notna())
    ok = w > 0
    return People(name, pop, list(facts), [f[0] for f in facts.values()], B[ok], w[ok] / w[ok].mean())
