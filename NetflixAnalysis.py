import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12,6)

df = pd.read_csv(r"C:\Users\BOSS\Desktop\ML\netflixdata.csv",sep="\t") 

print("First 5 rows:\n", df.head())
print("\nColumns:", df.columns.tolist())
print("\nShape of the dataset:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

df['country'] = df['country'].fillna("Unknown")
df['director'] = df['director'].fillna("Unknown")
df['cast'] = df['cast'].fillna("Unknown")
df['rating'] = df['rating'].fillna("Not Rated")

df['type'] = df['type'].str.strip()
df['listed_in'] = df['listed_in'].str.strip()

plt.figure()
sns.countplot(data=df, x='type', palette="viridis")
plt.title("Distribution of Movies and TV Shows on Netflix", fontsize=16, weight='bold')
plt.xlabel("Content Type", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.show()

top_countries = df['country'].value_counts().head(10)
plt.figure()
sns.barplot(x=top_countries.values, y=top_countries.index, palette="magma")
plt.title("Top 10 Content Producing Countries on Netflix", fontsize=16, weight='bold')
plt.xlabel("Number of Shows/Movies", fontsize=12)
plt.ylabel("Country", fontsize=12)
plt.show()

plt.figure()
df['release_year'].value_counts().sort_index().plot(marker='o', color='dodgerblue')
plt.title("Netflix Content Growth Over Years", fontsize=16, weight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Number of Shows/Movies", fontsize=12)
plt.grid(True)
plt.show()

genres = df['listed_in'].str.split(',').explode()
top_genres = genres.value_counts().head(10)

plt.figure()
sns.barplot(x=top_genres.values, y=top_genres.index, palette="coolwarm")
plt.title("Top 10 Netflix Genres", fontsize=16, weight='bold')
plt.xlabel("Number of Shows/Movies", fontsize=12)
plt.ylabel("Genre", fontsize=12)
plt.show()

plt.figure()
sns.countplot(y='rating', data=df, order=df['rating'].value_counts().index, palette="Set2")
plt.title("Distribution of Ratings on Netflix", fontsize=16, weight='bold')
plt.xlabel("Count", fontsize=12)
plt.ylabel("Rating", fontsize=12)
plt.show()

content_country_type = df.groupby(['country', 'type']).size().unstack(fill_value=0)
print("\nTop countries with Movies vs TV Shows:\n", content_country_type.sort_values(by='Movie', ascending=False).head(10))

numeric_cols = df.select_dtypes(include=np.number)
if not numeric_cols.empty:
    plt.figure()
    sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap", fontsize=16, weight='bold')
    plt.show()
