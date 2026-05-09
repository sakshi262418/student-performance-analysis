#importing libraries  
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#loading dataset
df = pd.read_csv("student-mat.csv", sep=";")
print(df.head())

# exploring dataset
print(df.info())
print(df.describe())
print(df.isnull().sum())
print ("rows and coloums:" ,df.shape)
print ("coloumn names", df.columns.tolist())

# visualization 
""" 
scatter plot for showing trend of study time vs final grade 
"""
plt.figure(figsize=(8,6))
sns.scatterplot (
    x = "studytime",
    y = "G3",
    data = df
)
plt.title ("study time vs final grade")

plt.savefig("images/scatter_plot.png")
plt.show()

"""
bar chart for showing comparision between average grades of males and females category
"""
plt.figure(figsize=(8,6))
sns.barplot ( x = "sex" , y = "G3" , data = df )
plt.title ("Average final grades by gender")

plt.savefig("images/bar_chart.png")
plt.show()

"""
pie chart for student ratio 
"""
plt.figure(figsize=(8,6))
gender_count = df [ "sex" ].value_counts()
plt.pie (
    gender_count,
    labels = gender_count.index,
    autopct = "%1.1f%%"
)
plt.title ("Gender Distribution")

plt.savefig("images/pie_chart.png")
plt.show()

"""
histogram for distribution of marks
"""
plt.figure(figsize=(8,6))
plt.hist(df["G3"])
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")

plt.savefig("images/histogram.png")
plt.show()

"""
heatmap 
"""
plt.figure(figsize=(18,12))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="Blues")

plt.title("Correlation Heatmap")

plt.savefig("images/heatmap.png")
plt.show()

# machine learning

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# input feature
X = df[[
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]]

# target output
y = df["G3"]

# split dataset 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# create model
model = LinearRegression()

# train model
model.fit(X_train, y_train)

# prediction
predictions = model.predict(X_test)

# print prediction
print("predicted value:")
print(predictions[:5])

# calculate score
score = r2_score(y_test, predictions)
print("\nModel Score:", score )

# compare actual and predicted values

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print("\nActual vs Predicted:")
print(comparison.head(10))