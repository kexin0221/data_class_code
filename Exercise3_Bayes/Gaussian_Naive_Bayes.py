# 导入必要库
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn import datasets
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. 加载数据
iris = datasets.load_iris()
X = iris.data  # 特征数据 (150个样本 x 4个特征)
y = iris.target  # 标签数据 (0,1,2 对应三种鸢尾花)
feature_names = iris.feature_names  # 特征名称
target_names = iris.target_names  # 类别名称

# 解决中文显示问题（如果系统不支持中文）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 2. 数据可视化
# 绘制前两个特征的散点图（初步观察分布）
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolor='k')
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
plt.title("鸢尾花数据集散点图（前两个特征）")
plt.colorbar(ticks=[0,1,2], label='类别', format=plt.FuncFormatter(lambda val, _: target_names[int(val)]))
plt.show()

# 3. 划分训练集和测试集
# 使用train_test_split函数划分数据集
# X: 特征数据
# y: 标签数据
# test_size=0.3: 测试集占30%，训练集占70%
# random_state=42: 设置随机种子，确保每次运行结果一致
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. 创建并训练模型
model = GaussianNB()  # 高斯朴素贝叶斯（假设特征服从正态分布）
model.fit(X_train, y_train)

# 5. 预测测试集并评估
# 使用训练好的模型对测试集进行预测
y_pred = model.predict(X_test)
# 计算模型在测试集上的准确率
# y_test: 测试集的真实标签
# y_pred: 模型预测的标签
accuracy = accuracy_score(y_test, y_pred)
print(f"模型准确率：{accuracy * 100:.2f}%")

# 6. 示例：预测新样本
new_sample = [[5.1, 3.5, 1.4, 0.2]]  # 输入新样本的特征值
predicted_class = model.predict(new_sample)
print(f"预测类别：{target_names[predicted_class[0]]}")