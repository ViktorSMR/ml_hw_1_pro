import re

import numpy as np
import pandas as pd

KGM_TO_NM = 9.80665

RAW_COLUMNS = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission',
               'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']


def parse_torque(s):
    if pd.isna(s):
        return np.nan, np.nan
    s = str(s).lower().replace(',', '')
    nums = re.findall(r'\d+\.?\d*', s)
    if not nums:
        return np.nan, np.nan
    value = float(nums[0])

    m = re.match(r'\s*[\d.]+\s*(nm|kgm)?', s)
    unit = m.group(1)
    if unit is None:
        if 'kgm' in s and 'nm' not in s.replace('kgm', ''):
            unit = 'kgm'
        elif 'nm' in s:
            unit = 'nm'
        else:
            unit = 'kgm' if value < 60 else 'nm'

    if unit == 'kgm' and value < 60:
        value *= KGM_TO_NM

    parts = re.split(r'@|\bat\b|/', s, maxsplit=1)
    rpm = np.nan
    if len(parts) > 1:
        rpm_nums = [float(x) for x in re.findall(r'\d+\.?\d*', parts[1])]
        if rpm_nums:
            rpm = max(rpm_nums)
    return value, rpm


def preprocess_units(df):
    df = df.copy()

    df['mileage'] = pd.to_numeric(df['mileage'].astype(str).str.split().str[0], errors='coerce')
    df.loc[df['mileage'] == 0, 'mileage'] = np.nan

    df['engine'] = pd.to_numeric(df['engine'].astype(str).str.replace(' CC', '', regex=False), errors='coerce')

    df['max_power'] = pd.to_numeric(df['max_power'].astype(str).str.replace('bhp', '', regex=False).str.strip(), errors='coerce')
    df.loc[df['max_power'] == 0, 'max_power'] = np.nan

    if 'max_torque_rpm' in df.columns:
        df['torque'] = pd.to_numeric(df['torque'], errors='coerce')
        df['max_torque_rpm'] = pd.to_numeric(df['max_torque_rpm'], errors='coerce')
    else:
        parsed = df['torque'].apply(parse_torque)
        df['torque'] = parsed.str[0].astype(float)
        df['max_torque_rpm'] = parsed.str[1].astype(float)

    for col in ['year', 'km_driven', 'seats']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def fill_missing(df, train_medians):
    df = df.copy()
    cols_with_na = list(train_medians)
    na_flag = df[cols_with_na].isna().any(axis=1).astype(int)
    df[cols_with_na] = df[cols_with_na].fillna(train_medians)
    df['engine'] = df['engine'].astype(int)
    df['seats'] = df['seats'].astype(int)
    return df, na_flag


def add_features(df, na_flag, reference_year=2021):
    X = df.drop(columns='selling_price', errors='ignore').copy()
    words = X['name'].str.split()
    X['brand'] = words.str[0]
    X['model'] = words.str[0] + ' ' + words.str[1]
    X = X.drop(columns='name')
    X['age'] = reference_year - X['year']
    X['age_sq'] = X['age'] ** 2
    X['log_km'] = np.log1p(X['km_driven'])
    X['log_power'] = np.log(X['max_power'])
    X['power_per_liter'] = X['max_power'] / (X['engine'] / 1000)
    X['torque_per_liter'] = X['torque'] / (X['engine'] / 1000)
    X['km_per_year'] = X['km_driven'] / (X['age'] + 1)
    X['first_owner'] = (X['owner'] == 'First Owner').astype(int)
    X['third_plus_owner'] = X['owner'].isin(['Third Owner', 'Fourth & Above Owner']).astype(int)
    X['owner12_dealer'] = (X['owner'].isin(['First Owner', 'Second Owner']) & X['seller_type'].isin(['Dealer', 'Trustmark Dealer'])).astype(int)
    X['was_missing'] = na_flag.values
    return X


def prepare(df_raw, artifact):
    missing = [c for c in RAW_COLUMNS if c not in df_raw.columns]
    if missing:
        raise ValueError(f'Missing collumns in data: {missing}')
    df = preprocess_units(df_raw)
    df, na_flag = fill_missing(df, artifact['train_medians'])
    return add_features(df, na_flag, artifact['reference_year'])


def predict_price(df_raw, artifact):
    X = prepare(df_raw, artifact)
    cols = artifact['num_features'] + artifact['cat_features']
    pred = artifact['model'].predict(X[cols])
    return np.exp(pred) if artifact['target_transform'] == 'log' else pred
