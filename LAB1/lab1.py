
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

print(data.head())
print(data.describe())

print("\nЗадание 1")
print(data['Sex'].value_counts())

print("\nЗадание 2")
print(data['Pclass'].value_counts().sort_index())
print(data.groupby(['Sex', 'Pclass']).size().unstack())
print((data['Pclass'] == 2).sum())

print("\nЗадание 3")
print("Медиана:", round(data['Fare'].median(), 2))
print("Стандартное отклонение:", round(data['Fare'].std(), 2))

print("\nЗадание 4")
print(data.groupby('Survived')['Age'].mean())
age_dead = data[data['Survived'] == 0]['Age'].mean()
age_survived = data[data['Survived'] == 1]['Age'].mean()
print("Погибшие:", round(age_dead, 2))
print("Выжившие:", round(age_survived, 2))

print("\nЗадание 5")
young = data[data['Age'] < 30]
old = data[data['Age'] > 60]
young_survival = young['Survived'].mean() * 100
old_survival = old['Survived'].mean() * 100
print("Молодые:", round(young_survival, 2), "%")
print("Пожилые:", round(old_survival, 2), "%")

print("\nЗадание 6")
survival_by_sex = data.groupby('Sex')['Survived'].mean() * 100

print("Мужчины:", round(survival_by_sex['male'], 2), "%")
print("Женщины:", round(survival_by_sex['female'], 2), "%")

print("\nЗадание 7")
male_names = data[data['Sex'] == 'male']['Name']
first_names = male_names.str.extract(
    r',\s*[^.]+\.\s+(\w+)',
    expand=False
)
print(first_names.value_counts().head(10))
print("Самое популярное имя:", first_names.value_counts().idxmax())

print("\nЗадание 8")
age_by_class = data.groupby(['Pclass', 'Sex'])['Age'].mean().unstack()
print(age_by_class)
mean_age = data.groupby('Pclass')['Age'].mean()
print(mean_age)
print("1.", age_by_class.loc[1, 'male'] > 40)
print("2.", age_by_class.loc[1, 'female'] > 40)
print("3.", (age_by_class['male'] > age_by_class['female']).all())
print("4.", mean_age.loc[1] > mean_age.loc[2] > mean_age.loc[3])


def age_category(age):
    if pd.isna(age):
        return np.nan
    elif age < 30:
        return 1
    elif age < 55:
        return 2
    else:
        return 3
data['Age_category'] = data['Age'].apply(age_category)
print(data['Age_category'].value_counts().sort_index())
