# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# ====================
# 任务1：生成线性可分数据
# ====================
X, y = make_classification(
    n_samples=200,  # 样本总数
    n_features=2,  # 二维特征
    n_redundant=0,  # 无冗余特征
    n_informative=2,  # 有效特征数
    n_classes=2,  # 二分类
    class_sep=3.0,  # 控制类别间距（确保线性可分）
    random_state=42
)

# 添加人工噪声（保持线性可分）
np.random.seed(42)  # 设置随机种子，确保每次运行结果一致
noise = np.random.normal(0, 0.3, (X.shape[0], 2))  # 生成正态分布的噪声
X += noise  # 将噪声添加到原始数据中

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 对特征矩阵X进行拟合和转换，使其均值为0，方差为1

# 可视化原始数据
# 创建绘图窗口，设置大小为12x4英寸
plt.figure(figsize=(12, 4))
# 创建1行3列的子图，并选择第一个子图
plt.subplot(131)
# 绘制散点图，颜色根据标签y区分，使用Paired颜色映射，点的边缘颜色为黑色
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.Paired, edgecolors='k')
plt.title("Original Data Distribution")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")


# ====================
# 任务2：线性SVM建模
# ====================
def plot_decision_boundary(clf, ax, title):
    # 创建网格坐标
    x_min, x_max = X_scaled[:, 0].min() - 0.5, X_scaled[:, 0].max() + 0.5
    y_min, y_max = X_scaled[:, 1].min() - 0.5, X_scaled[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    # 预测网格点类别
    Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # 绘制决策边界和支持向量
    # - levels=[-1, 0, 1] 分别表示负边界、决策边界和正边界
    # - 使用不同线型区分边界：虚线表示支持向量边界，实线表示决策边界
    ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1],
               alpha=0.5, linestyles=['--', '-', '--'])
    ax.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
               s=100, facecolors='none', edgecolors='k') #绘制支持向量：用空心圆表示，大小为100，边颜色为黑色
    ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.Paired, edgecolors='k')
    ax.set_title(title)


# 对比不同C值（正则化强度）
plt.subplot(132)
clf_small_c = SVC(kernel='linear', C=0.01) # 较小的正则化参数，表示对分类错误的惩罚较小，可能导致更大的间隔但更多的分类错误
clf_small_c.fit(X_scaled, y)
plot_decision_boundary(clf_small_c, plt.gca(), f"C=0.01 (SV: {len(clf_small_c.support_vectors_)})")

plt.subplot(133)
clf_large_c = SVC(kernel='linear', C=100) # 较大的正则化参数，表示对分类错误的惩罚较大，可能导致更小的间隔但更少的分类错误
clf_large_c.fit(X_scaled, y)
plot_decision_boundary(clf_large_c, plt.gca(), f"C=100 (SV: {len(clf_large_c.support_vectors_)})")

plt.tight_layout()
plt.show()

# ====================
# 任务3：边界稳定性分析
# ====================
# 添加异常值测试
# 创建两个异常值点，分别位于左下和右上
X_outliers = np.array([[-2.5, -2.5], [2.5, 2.5]])
# 为异常值点分配标签（0和1）
y_outliers = np.array([0, 1])
# 将异常值点添加到原始数据中，形成污染后的特征矩阵
X_contaminated = np.vstack([X_scaled, X_outliers])
# 将异常值标签添加到原始标签中，形成污染后的标签向量
y_contaminated = np.hstack([y, y_outliers])

# 训练对比模型
clf_clean = SVC(kernel='linear', C=1).fit(X_scaled, y)
clf_contaminated = SVC(kernel='linear', C=1).fit(X_contaminated, y_contaminated)

# 可视化对比
plt.figure(figsize=(10, 5))
plt.subplot(121)
plot_decision_boundary(clf_clean, plt.gca(), "Without Outliers")

plt.subplot(122)
plot_decision_boundary(clf_contaminated, plt.gca(), "With Outliers")
plt.scatter(X_outliers[:, 0], X_outliers[:, 1], s=100, c='red', marker='X', edgecolors='k')
plt.tight_layout()
plt.show()