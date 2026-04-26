import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Load Data
df = pd.read_csv('all_weekly_excess_deaths.csv')

# 2. Select columns for prediction
# We use Country, Week, and Population to predict Total Deaths
df = df[['country', 'week', 'population', 'total_deaths']].dropna()

# 3. Encoding
le_country = LabelEncoder()
df['country_enc'] = le_country.fit_transform(df['country'])

# 4. Features (X) and Target (y)
X = df[['country_enc', 'week', 'population']]
y = df['total_deaths']

# 5. Train
model = LinearRegression()
model.fit(X, y)

# 6. Save
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump({
        'le_country': le_country,
        'country_list': sorted(list(le_country.classes_)),
        'population_map': df.groupby('country')['population'].mean().to_dict()
    }, f)

print("Global Health Model Trained Successfully.")