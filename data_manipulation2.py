import pandas as pd
import sqlite3


consumption = pd.read_csv('Actual_consumption_202311110000_202511120100_Quarterhour.csv' , sep=';') 
consumption = pd.DataFrame(consumption)

generation = pd.read_csv('Actual_generation_202510310100_202511110100_Quarterhour.csv' , sep=';') 
generation = pd.DataFrame(generation)

prices = pd.read_csv('Day-ahead_prices_202311110000_202511120100_Quarterhour (1).csv' , sep=';')
prices = pd.DataFrame(prices)

balancing = pd.read_csv('Balancing_energy_202311110000_202511120100_Quarterhour_Month.csv' , sep=';')
balancing = pd.DataFrame(balancing)


print(prices.head())
print(consumption.head())
print(generation.head())
print(balancing.head())