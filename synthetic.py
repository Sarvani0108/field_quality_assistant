"""Synthetic complaint generator (NOT real data). Lets the whole pipeline run and be tested offline.
Contains a planted 'emerging issue' (Audi e-tron battery drain from 2023) so detection can be verified."""
from __future__ import annotations
import random
import pandas as pd

MODELS = {
    "BMW": ["X5", "3 SERIES", "I4", "IX"], "AUDI": ["Q5", "A4", "E-TRON", "Q4 E-TRON"],
    "PORSCHE": ["MACAN", "CAYENNE", "TAYCAN", "911"], "TOYOTA": ["CAMRY", "RAV4"], "FORD": ["F-150", "ESCAPE"],
}
ISSUES = {
    "battery_drain": ("Electrical System", [
        "VEHICLE BATTERY DRAINS OVERNIGHT AND CAR WILL NOT START IN THE MORNING.",
        "12V BATTERY DIED AFTER SITTING FOR TWO DAYS. DEALER FOUND PARASITIC DRAW.",
        "HIGH VOLTAGE BATTERY LOSES CHARGE WHILE PARKED, RANGE DROPPED SHARPLY.",
        "DASHBOARD SHOWS LOW BATTERY WARNING, CAR DEAD WITHOUT WARNING AFTER OVERNIGHT PARKING."]),
    "brake_noise": ("Service Brakes", [
        "BRAKES SQUEAL AND GRIND WHEN SLOWING DOWN, PADS WORN AFTER 8000 MILES.",
        "LOUD GRINDING NOISE FROM FRONT BRAKES, ROTORS SCORED PREMATURELY.",
        "BRAKE PEDAL FEELS SPONGY AND VIBRATES DURING BRAKING AT HIGHWAY SPEED."]),
    "engine_stall": ("Engine", [
        "ENGINE STALLS AT LOW SPEED WHILE TURNING, RESTARTS AFTER A FEW SECONDS.",
        "MOTOR CUTS OUT SUDDENLY ON THE HIGHWAY AND LOSES POWER STEERING.",
        "ENGINE HESITATES AND STALLS WHEN COMING TO A STOP AT TRAFFIC LIGHTS."]),
    "oil_leak": ("Engine", [
        "OIL LEAKING FROM VALVE COVER GASKET, OIL LEVEL LOW AND SMELL OF BURNING OIL.",
        "OIL PUDDLE UNDER CAR AFTER PARKING, LEAK AT THE OIL FILTER HOUSING."]),
    "transmission_jerk": ("Power Train", [
        "TRANSMISSION JERKS AND SHIFTS ROUGHLY BETWEEN SECOND AND THIRD GEAR.",
        "DUAL CLUTCH GEARBOX HESITATES FROM A STANDSTILL AND SLIPS WHEN ACCELERATING.",
        "DELAYED ENGAGEMENT WHEN SHIFTING INTO DRIVE, LURCHES FORWARD."]),
    "steering_noise": ("Steering", [
        "CLUNKING NOISE FROM STEERING COLUMN WHEN TURNING THE WHEEL AT LOW SPEED.",
        "STEERING FEELS LOOSE AND PULLS TO THE RIGHT, ALIGNMENT KEEPS FAILING.",
        "ELECTRIC POWER STEERING WARNING LIGHT AND SUDDEN HEAVY STEERING."]),
    "airbag_light": ("Air Bags", [
        "AIRBAG WARNING LIGHT STAYS ON, PASSENGER SEAT SENSOR FAULT REPORTED.",
        "SRS LIGHT ILLUMINATED, DEALER REPLACED OCCUPANT DETECTION MAT BUT FAULT RETURNED."]),
    "infotainment_freeze": ("Electrical System", [
        "INFOTAINMENT SCREEN FREEZES AND REBOOTS RANDOMLY, BACKUP CAMERA UNAVAILABLE.",
        "CENTRAL DISPLAY GOES BLACK AND NAVIGATION RESTARTS, SOFTWARE UPDATE DID NOT HELP."]),
    "ac_failure": ("Air Conditioning", [
        "AIR CONDITIONING BLOWS WARM AIR, COMPRESSOR FAILED AFTER TWO YEARS.",
        "CLIMATE CONTROL STOPS COOLING IN SUMMER HEAT, REFRIGERANT LEAK FOUND."]),
    "adas_false_brake": ("Forward Collision Avoidance", [
        "AUTOMATIC EMERGENCY BRAKING ACTIVATES FOR NO REASON ON EMPTY ROAD.",
        "ADAPTIVE CRUISE CONTROL BRAKES HARD FOR SHADOWS UNDER BRIDGES, PHANTOM BRAKING.",
        "LANE KEEP ASSIST PULLS THE CAR TOWARD THE SHOULDER UNEXPECTEDLY."]),
    "tire_wear": ("Tires", [
        "FRONT TIRES WEAR UNEVENLY ON INNER EDGE WITHIN 10000 MILES.",
        "TIRE PRESSURE SENSOR FAILS REPEATEDLY AND TIRES LOSE AIR SLOWLY."]),
    "charging_fault": ("Electrical System", [
        "CAR WILL NOT CHARGE AT PUBLIC FAST CHARGERS, CHARGING STOPS AT 80 PERCENT WITH ERROR.",
        "ONBOARD CHARGER FAULT MESSAGE, AC CHARGING INTERRUPTED REPEATEDLY."]),
}
FILLER = ["DEALER COULD NOT REPRODUCE THE PROBLEM.", "ISSUE HAS HAPPENED SEVERAL TIMES.", "I AM CONCERNED ABOUT SAFETY.",
          "VEHICLE IS STILL UNDER WARRANTY.", "REPAIR ATTEMPTED TWICE WITHOUT SUCCESS.", "", "", ""]
EV_ONLY = {"charging_fault"}
EV_MODELS = {"I4", "IX", "E-TRON", "Q4 E-TRON", "TAYCAN"}


def generate(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        make = rng.choices(list(MODELS), weights=[3, 3, 2, 3, 3])[0]
        model = rng.choice(MODELS[make])
        year = rng.randint(2019, 2024)
        tag = rng.choice(list(ISSUES))
        if tag in EV_ONLY and model not in EV_MODELS:
            tag = "battery_drain"
        # Planted emerging issue: Audi E-TRON battery drain grows from 2023
        if make == "AUDI" and model == "E-TRON" and year >= 2022 and rng.random() < 0.55:
            tag = "battery_drain"; year = rng.choice([2023, 2024, 2024])
        comp, texts = ISSUES[tag]
        fail_year = min(2024, year + rng.randint(0, 1))
        date = pd.Timestamp(fail_year, rng.randint(1, 12), rng.randint(1, 28))
        text = f"{rng.choice(texts)} {rng.choice(FILLER)} {rng.choice(FILLER)}".strip()
        rows.append(dict(cmplid=f"S{i:05d}", make=make, model=model, year=year,
                         faildate=date.strftime("%Y%m%d"), compdesc=comp.upper(), narrative=text, issue_tag=tag))
    return pd.DataFrame(rows)
