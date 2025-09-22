# Data Analysis with Pandas and Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=" * 60)
print("DATA ANALYSIS WITH PANDAS AND MATPLOTLIB")
print("=" * 60)

# TASK 1: LOAD AND EXPLORE THE DATASET


print("\n" + "="*50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*50)

try:
    # Load the Iris dataset
    iris_data = load_iris()
    
    # Create DataFrame
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("✅ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# Display first few rows
print("\n📊 First 5 rows of the dataset:")
print(df.head())

# Explore the structure of the dataset
print("\n📋 Dataset Information:")
print("Column Names:", df.columns.tolist())
print("\n🔍 Data Types:")
print(df.dtypes)

print("\n📈 Dataset Shape:", df.shape)
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))

# Check for missing values
print("\n🔎 Missing Values Check:")
missing_values = df.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("✅ No missing values found in the dataset!")
else:
    print("⚠️ Missing values detected. Cleaning required.")
    # Fill missing values (if any) - for numerical columns with mean
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col].fillna(df[col].mean(), inplace=True)
    print("✅ Missing values handled by filling with column means.")

# TASK 2: BASIC DATA ANALYSIS


print("\n" + "="*50)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

# Basic statistics of numerical columns
print("\n📊 Basic Statistics of Numerical Columns:")
numerical_stats = df.describe()
print(numerical_stats)

# Grouping by species and computing mean
print("\n🧮 Mean values by Species:")
species_analysis = df.groupby('species_name').agg({
    'sepal length (cm)': ['mean', 'std'],
    'sepal width (cm)': ['mean', 'std'],
    'petal length (cm)': ['mean', 'std'],
    'petal width (cm)': ['mean', 'std']
}).round(2)

print(species_analysis)

# Additional analysis - correlation between features
print("\n🔗 Correlation Matrix:")
correlation_matrix = df.select_dtypes(include=[np.number]).corr()
print(correlation_matrix.round(3))

# Key findings
print("\n" + "="*50)
print("KEY FINDINGS FROM ANALYSIS")
print("="*50)

findings = [
    f"• Dataset contains {len(df)} samples of iris flowers with {len(df.columns)-2} features",
    f"• Three species: {', '.join(df['species_name'].unique())}",
    f"• Petal length has the highest correlation with petal width ({correlation_matrix.loc['petal length (cm)', 'petal width (cm)']:.3f})",
    f"• Virginica has the largest average petal length ({df[df['species_name']=='virginica']['petal length (cm)'].mean():.2f} cm)",
    f"• Setosa has the smallest average petal dimensions"
]

for finding in findings:
    print(finding)


# TASK 3: DATA VISUALIZATION


print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Create a figure with subplots
fig = plt.figure(figsize=(16, 12))

# 1. Line Chart - Trends across sample indices (simulating time series)
print("\n📈 Creating Line Chart...")
plt.subplot(2, 2, 1)
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length', alpha=0.7, linewidth=1.5)
plt.plot(df.index, df['sepal width (cm)'], label='Sepal Width', alpha=0.7, linewidth=1.5)
plt.plot(df.index, df['petal length (cm)'], label='Petal Length', alpha=0.7, linewidth=1.5)
plt.plot(df.index, df['petal width (cm)'], label='Petal Width', alpha=0.7, linewidth=1.5)
plt.title('Feature Measurements Across Sample Index\n(Line Chart)', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Measurement (cm)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Bar Chart - Average petal length by species
print("📊 Creating Bar Chart...")
plt.subplot(2, 2, 2)
species_means = df.groupby('species_name')['petal length (cm)'].mean()
bars = plt.bar(species_means.index, species_means.values, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8, edgecolor='black', linewidth=1)
plt.title('Average Petal Length by Species\n(Bar Chart)', fontsize=14, fontweight='bold')
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Petal Length (cm)', fontsize=12)
plt.xticks(rotation=45)

# Add value labels on bars
for bar, value in zip(bars, species_means.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
             f'{value:.2f}', ha='center', va='bottom', fontweight='bold')

# 3. Histogram - Distribution of sepal length
print("📊 Creating Histogram...")
plt.subplot(2, 2, 3)
plt.hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='skyblue', 
         edgecolor='black', linewidth=1)
plt.axvline(df['sepal length (cm)'].mean(), color='red', linestyle='--', 
           linewidth=2, label=f'Mean: {df["sepal length (cm)"].mean():.2f} cm')
plt.title('Distribution of Sepal Length\n(Histogram)', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Scatter Plot - Sepal length vs Petal length
print("🔍 Creating Scatter Plot...")
plt.subplot(2, 2, 4)
colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}
for species in df['species_name'].unique():
    species_data = df[df['species_name'] == species]
    plt.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
               label=species.title(), alpha=0.7, s=50, color=colors[species], edgecolor='black')

plt.title('Sepal Length vs Petal Length\n(Scatter Plot)', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualization - Correlation Heatmap
print("\n🎨 Creating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, mask=mask, cbar_kws={"shrink": .8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

# Pairwise scatter plot matrix
print("📈 Creating Pairwise Relationships Plot...")
plt.figure(figsize=(12, 10))
numerical_columns = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
pd.plotting.scatter_matrix(df[numerical_columns], alpha=0.6, figsize=(12, 10), 
                          diagonal='hist', color='steelblue')
plt.suptitle('Pairwise Feature Relationships', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================================
# SUMMARY AND INSIGHTS
# ============================================================================

print("\n" + "="*60)
print("SUMMARY AND INSIGHTS")
print("="*60)

insights = [
    "\n🔍 DATA INSIGHTS:",
    "• The Iris dataset contains 150 samples with 4 numerical features",
    "• No missing values were found in the dataset",
    "• Strong positive correlation exists between petal length and width (0.963)",
    "• Virginica species has the largest petals, Setosa the smallest",
    "",
    "\n📊 VISUALIZATION INSIGHTS:",
    "• Line chart shows variation patterns across sample indices",
    "• Bar chart clearly distinguishes species by petal length",
    "• Histogram reveals sepal length follows approximately normal distribution",
    "• Scatter plot demonstrates clear species clustering by measurements",
    "",
    "\n🎯 BUSINESS IMPLICATIONS:",
    "• Petal measurements are more distinctive for species classification",
    "• Species can be effectively separated using these features",
    "• Strong feature correlations suggest potential for dimensionality reduction"
]

for insight in insights:
    print(insight)

print("\n✅ Analysis completed successfully!")
print("="*60)
