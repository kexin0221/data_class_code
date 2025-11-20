import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# ======================
# 1. 数据生成
# ======================
np.random.seed(42)
# 设置随机种子保证可重复性,确保每次运行代码时生成的随机数据相同

# 生成100个0到10之间的随机值作为x
x = np.linspace(0, 10, 100)

# 真实参数（待估计）
true_slope = 2.0  # 真实斜率
true_intercept = 5.0  # 真实截距

# 生成带噪声的y值（正态分布噪声）
y = true_slope * x + true_intercept + np.random.normal(0, 2, 100)
#添加均值为0，标准差为2的正态分布噪声，模拟现实数据中的随机误差

# ======================
# 2. 模型初始化
# ======================
# 参数初始化
theta0 = 0.0  # 截距初始值
theta1 = 0.0  # 斜率初始值

# 超参数设置
learning_rate = 0.01  # 学习率,控制参数更新的步长
iterations = 1000  # 迭代次数

# 存储损失历史
loss_history = []

# ======================
# 3. 梯度下降训练
# ======================
for i in range(iterations):
    # 计算预测值
    y_pred = theta0 + theta1 * x

    # 计算损失（均方误差）
    loss = np.mean((y_pred - y) ** 2)
    loss_history.append(loss)

    # 计算梯度
    d_theta0 = np.mean(y_pred - y)
    d_theta1 = np.mean((y_pred - y) * x)

    # 更新参数
    theta0 = theta0 - learning_rate * d_theta0
    theta1 = theta1 - learning_rate * d_theta1

    # 每100次打印进度
    if i % 100 == 0:
        print(f"Iteration {i}: loss = {loss:.4f}")

# ======================
# 4. 结果评估
# ======================
# 最终预测值
final_pred = theta0 + theta1 * x

# 计算R平方值
r2 = r2_score(y, final_pred)

# ======================
# 5. 结果可视化
# ======================
plt.figure(figsize=(12, 4))

# 子图1：原始数据和回归线
plt.subplot(1, 2, 1)
plt.scatter(x, y, label='Original Data', alpha=0.7)
plt.plot(x, final_pred, color='red', label='Regression Line')
plt.title('Linear Regression Fit')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

# 子图2：损失下降曲线
plt.subplot(1, 2, 2)
plt.plot(loss_history)
plt.title('Loss Convergence')
plt.xlabel('Iteration')
plt.ylabel('MSE')

plt.tight_layout()
plt.show()

# ======================
# 6. 结果分析
# ======================
print("\n========== 分析报告 ==========")
print(f"真实参数：截距 = {true_intercept}, 斜率 = {true_slope}")
print(f"估计参数：截距 = {theta0:.4f}, 斜率 = {theta1:.4f}")
print(f"R平方值: {r2:.4f}")
print("=" * 28)

# 残差分析
residuals = y - final_pred
plt.figure(figsize=(6, 4))
plt.scatter(final_pred, residuals, alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Residual Analysis')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.show()
