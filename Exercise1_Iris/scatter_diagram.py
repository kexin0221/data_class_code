import pandas as pd
data = pd.read_csv('iris.csv',index_col=0)
import matplotlib.pyplot as plt

# by Sepal
plt.figure(figsize=(12,8))
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, group in data.groupby('Species'):
    plt.scatter(group['Sepal.Length'], group['Sepal.Width'],
                label=species, color=colors[species], alpha=0.7)
plt.title('Scatter diagram of iris data set by Sepal')
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.legend(title='Species')
plt.show()

# by Petal
plt.figure(figsize=(12,8))
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, group in data.groupby('Species'):
    plt.scatter(group['Petal.Length'], group['Petal.Width'],
                label=species, color=colors[species], alpha=0.7)
plt.title('Scatter diagram of iris data set by Petal')
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.legend(title='Species')
plt.show()