import pandas as pd
data = pd.read_csv('iris.csv',index_col=0)
import matplotlib.pyplot as plt

colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
features = ['Sepal.Length', 'Sepal.Width', 'Petal.Length', 'Petal.Width']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Iris data set attribute histogram')

for i, feature in enumerate(features):
    ax = axes[i//2, i%2]
    for species, group in data.groupby('Species'):
        ax.hist(group[feature], bins=15, alpha=0.5, label=species, color=colors[species])
    ax.set_title(feature)
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.legend(title='Species')

plt.tight_layout()
plt.show()