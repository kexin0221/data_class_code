import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

# 加载数据
# 加载鸢尾花数据集
iris = datasets.load_iris()
# 获取特征数据（150个样本，每个样本4个特征）
X = iris.data
# 获取目标标签（150个样本对应的类别标签）
y = iris.target

# 标准化
scaler = StandardScaler()
# 创建 StandardScaler 类的实例
# 实例化一个 StandardScaler 对象，这个对象将用于对数据进行标准化
# 标准化是一种常见的数据预处理方法，用于将数据的均值调整为0，标准差调整为1

X_scaled = scaler.fit_transform(X)
#该方法首先使用 fit 方法计算特征数据 X 的均值和标准差
#然后使用这些统计量对数据进行标准化处理，得到标准化后的特征数据 X_scaled
#标准化的公式为 (X - mean) / std

# 协方差矩阵
cov_matrix = np.cov(X_scaled.T)

# 特征值分解
eigen_values, eigen_vectors = np.linalg.eig(cov_matrix)
# 特征值表示主成分的重要性，特征向量表示主成分的方向

# 方差解释率可视化
total = sum(eigen_values)
#计算特征值（eigen_values）的总和，用于 PCA 中计算总方差
var_exp = [(i/total) for i in sorted(eigen_values, reverse=True)]
#是一个列表，包含了每个主成分的方差贡献率
cum_var_exp = np.cumsum(var_exp)

# 解决中文显示问题（如果系统不支持中文）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

plt.bar(range(4), var_exp, alpha=0.5, align='center', label='个体方差贡献')
# alpha 是透明度，取值范围为 0 到 1，0 表示完全透明，1 表示完全不透明
plt.step(range(4), cum_var_exp, where='mid', label='累计方差贡献')
# where 参数指定了阶梯线的位置，'mid' 表示在每个数据点的中间位置绘制阶梯线
plt.xticks(range(4), ['Sepal.Length', 'Sepal.Width', 'Petal.Length', 'Petal.Width'])
plt.ylabel('方差贡献率')
plt.xlabel('主成分')
plt.legend()
plt.show()

# 选择主成分
sorted_index = np.argsort(eigen_values)[::-1]
sorted_vectors = eigen_vectors[:, sorted_index]
W = sorted_vectors[:, :2]

# 数据投影
X_pca = X_scaled.dot(W)

# 可视化
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap='viridis')
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.title('Iris PCA Projection')
plt.colorbar(label='Class')
plt.show()