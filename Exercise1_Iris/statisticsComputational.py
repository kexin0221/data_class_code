import pandas as pd
data = pd.read_csv('iris.csv',index_col=0)

mean_value = data.mean(numeric_only=True)
print("均值：")
print(mean_value)

max_value = data.max(numeric_only=True)
min_value = data.min(numeric_only=True)
print("最大值：")
print(max_value)
print("最小值：")
print(min_value)

quantiles_value = data.quantile([0.25, 0.5, 0.75], numeric_only=True)

Q1 = quantiles_value.loc[0.25]
Q2 = quantiles_value.loc[0.5]
Q3 = quantiles_value.loc[0.75]
IQR = Q3 - Q1
print("第一个四分位数：")
print(Q1)
print("第二个四分位数：")
print(Q2)
print("第三个四分位数：")
print(Q3)
print("四分位极差：")
print(IQR)