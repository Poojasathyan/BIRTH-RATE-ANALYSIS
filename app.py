import numpy as np # numpy used for mathematical operation on array
import pandas as pd # pandas used for data manipulation on dataframe
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings( "ignore" )
df=pd.read_csv("births.csv",header=0)
df.head()
df.head()
df.shape
df.dtypes
df.info()
df.nunique()
df.describe()
df.duplicated().sum().sum()
df.duplicated().sum()
df.duplicated()
df.isnull().sum()
df.isnull()
plt.figure(figsize=(20,2))
sns.heatmap(df.isnull(),yticklabels= False)
df['day'].shape
day_null_percent = (480/15547)*100
day_null_percent
# Checking the outliers using boxplot
numerical_df = df.select_dtypes(include=['float64', 'int64'])
# Create a boxplot for each numerical column
fig, axes = plt.subplots(nrows=1, ncols=numerical_df.shape[1], figsize=(20, 5))
for i, column in enumerate(numerical_df.columns):
 axes[i].boxplot(numerical_df[column])
 axes[i].set_title(column)
plt.show()
# Create a histogram for each numerical feature, to check how data has been
distributed
fig, axs = plt.subplots(nrows=1,ncols=4,figsize=(15, 6))
for i, feature in enumerate(numerical_df):
 ax = axs[i]
 numerical_df[feature].hist(ax=ax)
 ax.set_title(feature)
plt.tight_layout()
plt.show()
categoricalcal_df=df.select_dtypes(exclude=['float64','int64'])
new_df=pd.concat([numerical_df,categoricalcal_df],axis=1)
new_df.fillna(df.mean(numeric_only=True).round(1),inplace=True)
new_df.isnull().sum()
new_df.isnull()
from sklearn.preprocessing import LabelEncoder
# Assuming 'gender' is a categorical column in your DataFrame
le = LabelEncoder()
new_df['gender_encoded'] = le.fit_transform(new_df['gender'])
# Now, drop the original 'gender' column
new_df.drop(columns=['gender'], inplace=True)
new_df
#visualizing the correlation matrix
plt.figure(figsize=(10,5))
sns.heatmap(new_df.corr(),cbar=True,annot=True)
new_df.gender_encoded.value_counts()
# Plotting value counts of 'gender_encoded'
plt.figure(figsize=(8, 5))
new_df['gender_encoded'].value_counts().plot(kind='bar', color='skyblue')
plt.xlabel('Encoded Gender')
plt.ylabel('Count')
plt.title('Value Counts of Encoded Gender')
plt.show()
# Plotting for 'year'
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='year')
plt.title('Births by Year')
plt.xlabel('Year')
plt.ylabel('Number of Births')
plt.xticks(rotation=45)
plt.show()
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='month')
plt.title('Births by Month')
plt.xlabel('Month')
plt.ylabel('Number of Births')
plt.xticks(rotation=45)
plt.show()
def hist_plot(col):
 plt.figure(figsize=(5, 5))
 sns.kdeplot(data=new_df, x=col)
 plt.show()
# cols_numerical is a list of numerical column names
cols_numerical = ['year', 'month', 'day', 'births']
# Apply the hist_plot function to all numerical columns
for col in cols_numerical:
 hist_plot(col)
sns.displot(x='month', data=df, kind='hist', kde=True)
# Plotting for 'day'
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='day')
plt.title('Births by Day')
plt.xlabel('Day')
plt.ylabel('Number of Births')
plt.xticks(rotation=45)
plt.show()
# Plotting for 'gender'
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='gender')
plt.title('Distribution of Gender')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()
# Scatter plot for 'year' vs 'births'
plt.figure(figsize=(10, 6))
plt.scatter(df['year'], df['births'], alpha=0.5)
plt.title('Scatter Plot of Births Over Years')
plt.xlabel('Year')
plt.ylabel('Number of Births')
plt.show()
# Pie chart for 'gender'
plt.figure(figsize=(6, 6))
gender_counts = df['gender'].value_counts()
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
colors=['skyblue', 'lightcoral'])
plt.title('Gender Distribution')
plt.show()
