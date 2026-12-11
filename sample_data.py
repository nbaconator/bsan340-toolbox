"""Generate and load the reproducible supply chain and freight sample."""

from pathlib import Path

import numpy as np
import pandas as pd


SAMPLE_DATA_PATH = Path(__file__).with_name("sample_freight_logistics.csv")


def make_sample_data(seed: int = 42) -> pd.DataFrame:
    """Create 500 realistic synthetic shipments with exactly 12 predictor missings."""
    rng = np.random.default_rng(seed)
    n = 500
    hubs = np.array(["Chicago", "Dallas", "Atlanta", "Newark"])
    carriers = np.array(["UPS", "FedEx", "DHL", "Regional_Freight"])

    warehouse = rng.choice(hubs, size=n, p=[0.30, 0.24, 0.25, 0.21])
    carrier = rng.choice(carriers, size=n, p=[0.32, 0.30, 0.18, 0.20])
    distance = rng.uniform(50, 1800, size=n).round(1)
    weight = rng.uniform(2, 120, size=n).round(1)
    weather = rng.uniform(1, 10, size=n).round(1)
    expedited = rng.choice(["Yes", "No"], size=n, p=[0.28, 0.72])

    carrier_cost = pd.Series(carrier).map({
        "UPS": 0.0, "FedEx": 3.5, "DHL": 1.5, "Regional_Freight": 9.0,
    }).to_numpy()
    hub_cost = pd.Series(warehouse).map({
        "Chicago": 2.0, "Dallas": -1.0, "Atlanta": 1.0, "Newark": 4.0,
    }).to_numpy()
    expedited_cost = (expedited == "Yes") * 45.0
    cost_noise = rng.normal(0, 12.0, size=n)
    shipping_cost = np.maximum(
        5.0,
        18.0 + 0.18 * distance + 0.65 * weight + expedited_cost
        + carrier_cost + hub_cost + cost_noise,
    ).round(2)

    regional_effect = (carrier == "Regional_Freight") * 0.95
    hub_delay_effect = pd.Series(warehouse).map({
        "Chicago": 0.00, "Dallas": -0.08, "Atlanta": 0.12, "Newark": 0.22,
    }).to_numpy()
    expedited_effect = (expedited == "Yes") * -1.10
    log_odds = (-1.55 + 0.44 * (weather - 5.5)
                + 0.00125 * (distance - 800)
                + regional_effect + hub_delay_effect + expedited_effect)
    delay_probability = 1 / (1 + np.exp(-log_odds))
    delayed = rng.binomial(1, delay_probability, size=n)

    frame = pd.DataFrame({
        "Shipment_ID": [f"SHP-{shipment_id}" for shipment_id in range(1001, 1501)],
        "Warehouse_Hub": warehouse,
        "Carrier": carrier,
        "Distance_Miles": distance,
        "Package_Weight_Lbs": weight,
        "Weather_Severity_Score": weather,
        "Expedited_Service": expedited,
        "Shipping_Cost_USD": shipping_cost,
        "Delayed_Delivery": delayed.astype(int),
    })

    # Spread exactly twelve missing values over predictor fields, never outcomes.
    missing_plan = {
        "Package_Weight_Lbs": 3,
        "Weather_Severity_Score": 3,
        "Distance_Miles": 2,
        "Warehouse_Hub": 1,
        "Carrier": 1,
        "Expedited_Service": 2,
    }
    for column, count in missing_plan.items():
        rows = rng.choice(frame.index.to_numpy(), size=count, replace=False)
        frame.loc[rows, column] = np.nan
    return frame


def load_sample_data() -> pd.DataFrame:
    """Load the checked-in sample CSV used by the sidebar button."""
    return pd.read_csv(SAMPLE_DATA_PATH)
