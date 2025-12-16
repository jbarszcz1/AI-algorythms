import numpy as np
import pandas as pd
import csv
import math
from sklearn.model_selection import train_test_split


def clean_data():
    df = pd.read_csv("data/cardio_train.csv", sep=';')
    df = df.drop(labels="id", axis=1)
    df = df[df["ap_hi"].between(80, 370)]
    df = df[df["ap_lo"].between(60, 360)]
    df = df[df["age"].between(14000, 22000)]
    df = df[df["height"].between(120, 200)]
    df = df[df["weight"].between(40, 150)]

    df['age'] = pd.cut(df['age'], bins=5, labels=[0, 1, 2, 3, 4])
    df['height'] = pd.cut(df['height'], bins=5, labels=[0, 1, 2, 3, 4])
    df['weight'] = pd.cut(df['weight'], bins=5, labels=[0, 1, 2, 3, 4])
    df['ap_hi'] = pd.cut(df['ap_hi'], bins=5, labels=[0, 1, 2, 3, 4])
    df['ap_lo'] = pd.cut(df['ap_lo'], bins=5, labels=[0, 1, 2, 3, 4])

    df.to_csv('data/clean_data.csv')



clean_data()
