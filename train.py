import pandas as pd 
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv('Salary.csv') 

x = df[['Experience']]
y = df['Salary_Rupees']

LR = LinearRegression() # Initiate the model
LR.fit(x,y) # fit the model

print("b0 intercept: ", LR.intercept_)
print("b1 slope", LR.coef_)
