import pandas as pd
data = pd.read_csv('Exercise1_Iris/iris.csv', index_col=0)

# mean_value = data.mean(numeric_only=True)
# print("均值：")
# print(mean_value)
#
# max_value = data.max(numeric_only=True)
# min_value = data.min(numeric_only=True)
# print("最大值：")
# print(max_value)
# print("最小值：")
# print(min_value)
#
# quantiles_value = data.quantile([0.25, 0.5, 0.75], numeric_only=True)
#
# Q1 = quantiles_value.loc[0.25]
# Q2 = quantiles_value.loc[0.5]
# Q3 = quantiles_value.loc[0.75]
# IQR = Q3 - Q1
# print("第一个四分位数：")
# print(Q1)
# print("第二个四分位数：")
# print(Q2)
# print("第三个四分位数：")
# print(Q3)
# print("四分位极差：")
# print(IQR)

import matplotlib.pyplot as plt

# 绘制盒状图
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

# # 绘制散点图
# plt.figure(figsize=(10, 6))
# for Species, group in data.groupby('Species'):
#     plt.scatter(group['Sepal.Length'], group['Sepal.Width'], label=Species)
# plt.title('Iris dataset scatter plot by Species')
# plt.xlabel('Sepal Length')
# plt.ylabel('Sepal Width')
# plt.legend()
# plt.show()