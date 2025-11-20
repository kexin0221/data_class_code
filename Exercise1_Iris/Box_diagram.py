import pandas as pd
data = pd.read_csv('iris.csv',index_col=0)
import matplotlib.pyplot as plt

plt.figure(figsize=(12,8))
colors = ['lightblue', 'lightgreen', 'pink']
for i, species in enumerate(data['Species'].unique()):
    species_data = data[data['Species'] == species]
    box = plt.boxplot([species_data[col] for col in ['Sepal.Length', 'Sepal.Width', 'Petal.Length', 'Petal.Width']],
                positions=[x + 0.2 * i for x in range(1, 5)],
                widths=0.15,
                patch_artist=True,
                tick_labels=['Sepal.Length', 'Sepal.Width', 'Petal.Length', 'Petal.Width'] if i == 0 else None)
    for patch in box['boxes']:
        patch.set_facecolor(colors[i])

plt.title('Iris dataset boxplot by Species')
plt.xlabel('Features')
plt.ylabel('Values')
plt.xticks([1.2, 2.2, 3.2, 4.2], ['Sepal.Length', 'Sepal.Width', 'Petal.Length', 'Petal.Width'])
legend = plt.legend(data['Species'].unique(), title='Species')
for i, patch in enumerate(legend.get_patches()):
    patch.set_color(colors[i])
plt.show()