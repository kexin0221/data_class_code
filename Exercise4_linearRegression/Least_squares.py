import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

# ======================
# 1. 数据生成（带噪声的线性数据）
# ======================
np.random.seed(43)  # 固定随机种子

# 生成100个x值（0到10均匀分布）
x = np.linspace(0, 10, 100)

# 真实参数
true_slope = 2.0  # 真实斜率
true_intercept = 5.0  # 真实截距

# 生成带噪声的y值（正态分布噪声）
y = true_slope * x + true_intercept + np.random.normal(0, 2, 100)


# ======================
# 2. 最小二乘法求解
# ======================
# 方法一：使用解析解公式计算
def ordinary_least_squares(x, y):
    # 计算斜率的分子：x与y的协方差
    numerator = np.sum((x - np.mean(x)) * (y - np.mean(y)))
    # 计算斜率的分母：x的方差
    denominator = np.sum((x - np.mean(x)) ** 2)
    # 计算斜率：协方差除以方差
    slope = numerator / denominator

    # 计算截距
    intercept = np.mean(y) - slope * np.mean(x)
    return slope, intercept


# 方法二：使用矩阵运算（正规方程）
def matrix_ols(x, y):
    X = np.vstack([np.ones_like(x), x]).T  # 添加截距项
    # X.T @ X: 计算设计矩阵的转置与自身的乘积
    # np.linalg.inv(): 计算矩阵的逆
    # @ X.T @ y: 将结果与设计矩阵的转置和响应变量相乘
    theta = np.linalg.inv(X.T @ X) @ X.T @ y
    return theta[0], theta[1]  # 返回截距和斜率


# 两种方法计算结果
slope_formula, intercept_formula = ordinary_least_squares(x, y)
intercept_matrix, slope_matrix = matrix_ols(x, y)  # 注意参数顺序

# ======================
# 3. 结果评估
# ======================
# 生成预测值
y_pred = intercept_formula + slope_formula * x

# 计算评估指标
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)

# ======================
# 4. 可视化
# ======================
plt.figure(figsize=(12, 4))

# 子图1：回归拟合效果
plt.subplot(1, 2, 1)
plt.scatter(x, y, label='Original Data', alpha=0.6)
plt.plot(x, y_pred, 'r-', label='Regression Line')
plt.title('Linear Regression Fit')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

# 子图2：残差分析
plt.subplot(1, 2, 2)
residuals = y - y_pred
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(0, color='r', linestyle='--')
plt.title('Residual Analysis')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')

plt.tight_layout()
plt.show()

# ======================
# 5. 结果分析报告
# ======================
print("========== 分析报告 ==========")
print(f"真实参数：斜率={true_slope}, 截距={true_intercept}")
print(f"公式法计算结果：斜率={slope_formula:.4f}, 截距={intercept_formula:.4f}")
print(f"矩阵法计算结果：斜率={slope_matrix:.4f}, 截距={intercept_matrix:.4f}")
print(f"R平方值：{r2:.4f}")
print(f"均方误差(MSE)：{mse:.4f}")
print("=" * 28)
